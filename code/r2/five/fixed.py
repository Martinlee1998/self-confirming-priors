"""Fixed-width recurrent inference for paired five-achievement experiments."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('MEND_EXPERIMENT_ROOT', CODE.parent/'outputs/five_runtime')).resolve()
if not (ROOT/'RUNTIME_MANIFEST.json').is_file():
    raise FileNotFoundError('Run code/r2/five/prepare.py first, or set MEND_EXPERIMENT_ROOT')
os.environ['MEND_EXPERIMENT_ROOT'] = str(ROOT)
if 'MEND_EXPERIMENT_ROOT' in os.environ:
    os.environ.update(PC3_V9_ROOT=str(ROOT / 'alpagd-pc3-v9-observation-consistent-20260818-r1'),
                      PC3_V10_ROOT=str(ROOT / 'pc3_v10_real_20260820'),
                      PC3_V10_SRC=str(ROOT / 'pc3_v10_real_20260820/src'),
                      PC3_V11_SRC=str(ROOT / 'pc3_v11_graph_recovery_20260826/src'))
MC = ROOT / 'neucom_20261120_round3/matched_comparators'
TIMEOUT = ROOT / 'neucom_20261120_incremental/timeout_validation'
sys.path.insert(0, str(TIMEOUT))
os.environ['D_MATCHED_ENGINE'] = str(MC)
import engine as d

m = d.m
d.ARCH = m.ARCHIVE = ROOT
WIDTH = 32


def released_actor(actor):
    """Use behavior weights only. The training containers are not required."""
    if str(CODE) not in sys.path:
        sys.path.append(str(CODE))
    from frozen_five import load, POLICIES
    path = ROOT/'checkpoints'/f'controller_{actor}'/'behavior_weights.pt'
    model = load(path, actor, 'cuda')
    role, digest = POLICIES[actor]
    return model, dict(actor=actor,role=role,sha256=digest,path=str(path.relative_to(ROOT)))


d.load_actor = released_actor


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    m.ensure_sources()


@torch.inference_mode()
def fixed_policy(model, batch, hidden, indices):
    """Pad by reusing the first live lane; discard its copies before any draw."""
    count = len(indices)
    assert count and len(set(indices)) == count
    pieces = []
    for start in range(0, count, WIDTH):
        active = indices[start:start + WIDTH]
        n = len(active)
        slots = torch.as_tensor(active + [active[0]] * (WIDTH - n), device='cuda', dtype=torch.long)
        rows = np.arange(start, start + WIDTH)
        rows[n:] = start
        inputs = {k: torch.from_numpy(np.ascontiguousarray(v[:, rows])).to('cuda')
                  for k, v in batch.items()}
        out = model(**inputs, hidden=hidden.index_select(0, slots))
        logits = out['policy_logits'][0]
        assert logits.shape == (WIDTH, 17)
        probs = torch.softmax(logits, dim=-1)
        valid = torch.isfinite(out['final_hidden']).all() & torch.isfinite(out['value']).all()
        valid &= torch.isfinite(logits).all()
        pieces.append(torch.where(valid, probs[:n], float('nan')))
        hidden.index_copy_(0, slots[:n], out['final_hidden'][:n])
    result = torch.cat(pieces, dim=0).cpu().numpy()
    if not np.isfinite(result).all() or np.max(np.abs(result.sum(axis=1) - 1)) > 2e-6:
        raise RuntimeError('Invalid policy probabilities or recurrent output')
    return result


@torch.inference_mode()
def serial(model, lanes):
    hidden = model.initial_hidden(len(lanes), device='cuda')
    start = time.monotonic()
    actions = 0
    while True:
        ix = [i for i, lane in enumerate(lanes) if not lane.done]
        if not ix:
            break
        batch = m.stack([lanes[i].inputs() for i in ix])
        probs = fixed_policy(model, batch, hidden, ix)
        for i, cdf in zip(ix, probs.cumsum(axis=1, dtype=np.float64)):
            lanes[i].advance(cdf)
        actions += len(ix)
    return dict(actions=actions, wall=time.monotonic() - start, width=WIDTH,
                peak_cuda_bytes=torch.cuda.max_memory_allocated())


def smoke(outdir):
    setup()
    outdir.mkdir(parents=True, exist_ok=False)
    base = m.BASE['P2']
    actor, stream = m.CONTROLLERS[0], 301
    model, metadata = d.load_actor(actor)
    bank = next(b['eligible'] for b in m.read(MC / 'smoke/native_bank.json')
                if (b['prior'], b['stream'], b['phase']) == ('P2', stream, 'acq'))
    arms = ('N', 'ES', 'G')
    graphs = {a: base._initial_corrupt_graph().to_json() for a in arms}
    histories = {a: {} for a in arms}
    for entry in bank[:2]:
        world = entry['world']
        uniforms = m.uniform_set(actor, world, stream, 'acq')
        handles = []
        try:
            for i, _ in enumerate(arms):
                hands = m.replay_prefix(world, entry['prefix'], ordinal=i)
                handles.append(hands)
                m.assert_equal_handoff(handles[0], hands)
            assert m.start_digest(handles[0], entry['prefix']) == entry['digest']
            lanes = [m.Lane(base, h, a, 'acq', graphs[a], histories[a], uniforms, world)
                     for a, h in zip(arms, handles)]
            timing = serial(model, lanes)
            outcomes = {lane.arm: lane.outcome() for lane in lanes}
            assert outcomes['G']['decisions'][0] == outcomes['N']['decisions'][0]
            assert outcomes['ES']['decisions'][0][-1] is not None
            after = {lane.arm: lane.provider.graph.to_json() for lane in lanes}
            m.save(outdir / f'{world}.json', dict(world=world, arms=outcomes, timing=timing,
                   model=metadata, before=graphs, after=after, history=histories))
            graphs = after
            print(world, timing, {a: row['decisions'][:2] for a, row in outcomes.items()}, flush=True)
        finally:
            for h in handles:
                h.close()


if __name__ == '__main__':
    smoke(Path(sys.argv[1]))
