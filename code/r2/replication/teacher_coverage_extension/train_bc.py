"""Fresh ABCDE imitation fits on the frozen 512-map demonstration corpus."""
import argparse
from bisect import bisect_right
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F


SEEDS = (29001103, 29001104, 29001105, 29001106)
TARGETS = ['place_table', 'make_wood_pickaxe', 'collect_stone', 'make_stone_pickaxe', 'collect_iron']
FIELDS = ('pixels', 'hud16', 'achieved22', 'prev_action', 'prev_observable_achievement_delta',
          'ego_delta', 'facing', 'episode_boundary', 'target_onehot5', 'normalized_target_age')
CORPUS = '2d8fbd98f111d0b1833ba2407a93400097ec869cc5906da352ebe047a8b9abfa'
INPUTS = '8c1935c983dd18e2e76154d40f8ea84fb9ba352cb530642222a09d1b1608cafc'
ROLE = 'canonical_fullmap_teacher_BC4000'
UPDATES = 4000


def sha(data):
    return hashlib.sha256(data).hexdigest()


def parameters(model):
    return sha(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters()))


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def factory(runtime):
    root = runtime.resolve(strict=True)
    v9 = root / 'alpagd-pc3-v9-observation-consistent-20260818-r1'
    v10 = root / 'pc3_v10_real_20260820/src'
    if not (v10 / 'four_controller_bc_pilot.py').is_file():
        raise FileNotFoundError(v10 / 'four_controller_bc_pilot.py')
    sys.path[:0] = [str(v9.resolve(strict=True)), str(v10)]
    from four_controller_bc_pilot import _new_model_optimizer
    return _new_model_optimizer


def corpus(path):
    if sha(path.read_bytes()) != CORPUS:
        raise ValueError('Expected the original 512-map canonical corpus')
    with np.load(path, allow_pickle=False) as z:
        inputs = {k: torch.from_numpy(z[k]).unsqueeze(1) for k in FIELDS}
        labels, worlds = z['strong_labels'], z['world_ids']
    resets = np.flatnonzero(inputs['episode_boundary'].numpy()).tolist()
    assert len(labels) == 21143 and resets[0] == 0
    assert np.array_equal(worlds[resets], np.arange(31600000, 31600512))
    prev = inputs['prev_action'].numpy().reshape(-1)
    for lo, hi in zip(resets, resets[1:] + [len(labels)], strict=True):
        assert prev[lo] == -1 and np.array_equal(prev[lo+1:hi], labels[lo:hi-1])
    return inputs, resets, labels, worlds


def sample_plan(seed, n):
    rng = np.random.default_rng(np.random.SeedSequence([20261118, seed, 31600000]))
    return rng.integers(0, n, size=(UPDATES, 2))


def check(new_model, n):
    """Verify the original controller's initialization and sampler without taking a step."""
    first, _ = new_model(controller_seed=29001101, device=torch.device('cpu'))
    assert parameters(first) == '2f8b41ed2fde644a563f53bae492e6d432d5190946a64aae52cd39d901f99279'
    assert sha(sample_plan(29001101, n).tobytes()) == 'e3435cd1ef0a4ed34f61b96f1c4a78fcb2fcf20b77c57a9116e5e8a3a9e47763'
    print('Corpus, initialization and sample plan match the original BC4000 fit.')


def view(inputs, ix, device):
    return {k: v[ix].to(device) for k, v in inputs.items()}


def forward_lane(model, inputs, resets, start, device):
    """Reconstruct hidden state from the true boundary before the 128 supervised rows."""
    begin = resets[bisect_right(resets, start) - 1]
    hidden = model.initial_hidden(1, device=device)
    with torch.no_grad():
        for lo in range(begin, start, 64):
            batch = view(inputs, slice(lo, min(lo + 64, start)), device)
            hidden = model(**batch, hidden=hidden)['final_hidden'].detach()
    indices = (np.arange(128) + start) % len(inputs['pixels'])
    return model(**view(inputs, indices, device), hidden=hidden), indices


def fit(new_model, seed, out, inputs, resets, labels, worlds):
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(.42)
    plan = sample_plan(seed, len(labels))
    model, optimizer = new_model(controller_seed=seed, device=device)
    identity = dict(seed=seed, role='strong', parent=None, initial_sha256=parameters(model),
                    sample_plan_sha256=sha(plan.tobytes()), public_inputs_sha256=INPUTS)
    protocol = dict(**identity, corpus_sha256=CORPUS, samples=[20261118, seed, 31600000],
                    torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    numpy=np.__version__, script_sha256=sha(Path(__file__).read_bytes()),
                    updates=UPDATES, spans=2, length=128, lr=2.5e-4, clip=1., tf32=False)
    record = out / 'protocol.json'
    if record.exists():
        if json.loads(record.read_text()) != protocol:
            raise ValueError('Training configuration changed; use a separate output directory')
    else:
        save(record, protocol)
    if (out / 'complete.json').exists():
        print(f'{seed} already complete')
        return
    np.save(out / 'sampling.npy', plan, allow_pickle=False)
    checkpoint = out / 'checkpoint.pt'
    first = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        assert all(state[k] == v for k, v in identity.items())
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        first = state['updates']
        assert 0 < first <= UPDATES and first % 250 == 0
        del state
    started = time.monotonic()
    for update in range(first, UPDATES):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for start in plan[update]:
            result, idx = forward_lane(model, inputs, resets, int(start), device)
            teacher = torch.from_numpy(labels[idx]).long().to(device)
            loss = F.cross_entropy(result['policy_logits'].reshape(-1, 17), teacher) / 2
            if not torch.isfinite(loss):
                raise ArithmeticError('Nonfinite imitation loss')
            loss.backward()
            losses.append(float(loss))
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True))
        optimizer.step()
        done = update + 1
        if done % 25 == 0:
            progress = dict(seed=seed, updates=done, loss=sum(losses), gradient=norm,
                            elapsed_seconds=time.monotonic()-started, from_update=first,
                            peak_vram_bytes=torch.cuda.max_memory_allocated())
            save(out / 'live_progress.json', progress)
            print(json.dumps(progress), flush=True)
        if done % 250 == 0:
            temp = checkpoint.with_suffix('.tmp')
            torch.save(dict(**identity, updates=done, model=model.state_dict(),
                            optimizer=optimizer.state_dict()), temp)
            temp.replace(checkpoint)
    assert all(int(state['step']) == UPDATES for state in optimizer.state.values())
    weights = out / 'behavior_weights.pt'
    payload = dict(format='MEND-five-target-behavior-weights-v1', actor=seed, role=ROLE,
                   target_order=TARGETS, state_dict=model.cpu().state_dict())
    torch.save(payload, weights.with_suffix('.tmp'))
    weights.with_suffix('.tmp').replace(weights)
    used = np.unique((plan[:, :, None] + np.arange(128)).reshape(-1) % len(labels))
    final = dict(**identity, updates=UPDATES, label_positions=UPDATES*256,
                 unique_physical_rows_sampled=len(used), unique_maps_sampled=len(np.unique(worlds[used])),
                 elapsed_seconds_this_invocation=time.monotonic()-started,
                 updates_this_invocation=UPDATES-first, final_model_sha256=parameters(model),
                 checkpoint_sha256=sha(checkpoint.read_bytes()), behavior_sha256=sha(weights.read_bytes()))
    save(out / 'complete.json', final)
    print(json.dumps(final), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime', type=Path, required=True, help='Five-target runtime root')
    p.add_argument('--corpus', type=Path, default=Path(__file__).parent / 'data/corpus.npz')
    p.add_argument('--seed', type=int, choices=SEEDS)
    p.add_argument('--out', type=Path)
    p.add_argument('--check', action='store_true', help='CPU only; no updates or output files')
    args = p.parse_args()
    if not __debug__:
        p.error('Run without -O')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    new_model = factory(args.runtime)
    data = corpus(args.corpus)
    if args.check:
        check(new_model, len(data[2]))
        return
    if not args.out or not args.seed:
        p.error('Provide both --out and --seed to train')
    out = args.out / f'{args.seed}_strong'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(new_model, args.seed, out, *data)


if __name__ == '__main__':
    main()
