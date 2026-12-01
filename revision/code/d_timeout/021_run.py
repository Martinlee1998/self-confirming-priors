"""Round-3 paired acquisition experiments. Frozen CUDA inference, CPU env shards."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ARCHIVE = Path(os.environ['MEND_EXPERIMENT_ROOT'])
CONTROLLERS = tuple(range(2026081911, 2026081915))
CONTEXTS = tuple((p, s) for p in ('P1', 'P2') for s in (301, 302))
ACQ = ('N', 'ES', 'Random', 'Uncertainty', 'DI', 'G', 'U')
EVAL = (*ACQ, 'SEA-A')
CHALLENGE_ARMS = tuple(a for a in ACQ if a not in ('N', 'U'))
SHARED_EDGE = ('Random', 'Uncertainty', 'DI')
HORIZON, WINDOW = 10_000, 1_000
SCHEMA = 'neucom-r3-common-bank-v1'


def load(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def ensure_sources():
    global BASE, RULES, SEA, HandoffError, PlannerError, plan_prefix
    global replay_prefix, assert_equal_handoff, LiveObservableAdapter
    BASE = {
        'P1': load('matched_v15', ARCHIVE/'pc3_v15_p1_evidence_seeking_20260828/src/run_p1_evidence_seeking.py'),
        'P2': load('matched_v13', ARCHIVE/'pc3_v13_evidence_seeking_20260827/src/run_evidence_seeking.py'),
    }
    RULES = load('matched_v18_rules', ARCHIVE/'pc3_v18_selector_fixtures_20260828/src/pc3_v18_discriminating_selector_baselines/selector_rules.py')
    SEA = load('matched_v16_sea', ARCHIVE/'pc3_v16_sea_adapted_20260828/src/pc3_v16_sea_adapted_dependency_recovery/run_sea_adapted_dependency_recovery.py')
    from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import (
        HandoffError, assert_equal_handoff, plan_prefix, replay_prefix)
    from experiments.alpagd_rl.formal_20260810.q0_state_bank.planner import PlannerError
    from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.live_adapter import LiveObservableAdapter
    for base in BASE.values():
        assert (base.HORIZON, base.TARGET_WINDOW, base.TARGETS) == (HORIZON, WINDOW, tuple('ABCDE'))
        memory = base.PROTOCOL['pair_memory']
        assert (memory['max_challenges_per_world'], memory['zero_yield_attempts_before_cooldown'], memory['cooldown_worlds']) == (3, 3, 3)


def save(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(row, sort_keys=True, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(handle.read()).hexdigest()


def start_digest(handoff, prefix):
    rng = handoff.environment_rng
    meta = [list(prefix), handoff.inventory, handoff.achievements, handoff.player_position,
            handoff.player_facing, handoff.environment_time, handoff.health,
            rng[0], rng[1].tolist(), int(rng[2]), int(rng[3]), float(rng[4])]
    return hashlib.sha256(handoff.observation().tobytes() + handoff.semantic.tobytes()
                          + json.dumps(meta, sort_keys=True).encode()).hexdigest()


def planning_set(prior, stream, phase, smoke):
    start = (33990001 if smoke else 33000001) + (100000 if prior == 'P2' else 0)
    start += (stream - 301) * 1000 + (200 if phase == 'eval' else 0)
    required = 2 if smoke else 40 if phase == 'acq' else 100
    return range(start, start + required + 16), required


def qualify(args):
    prior, stream, phase, smoke = args
    candidates, required = planning_set(prior, stream, phase, smoke)
    eligible, excluded = [], []
    t = time.monotonic()
    for world in candidates:
        try:
            prefix = plan_prefix(world)
            handoff = replay_prefix(world, prefix, ordinal=0)
            try:
                eligible.append(dict(world=world, prefix=list(prefix), digest=start_digest(handoff, prefix)))
            finally:
                handoff.close()
        except (HandoffError, PlannerError) as exc:
            if not ((isinstance(exc, PlannerError) and str(exc) in ('terminal_or_horizon', 'no_reachable_goal'))
                    or (isinstance(exc, HandoffError) and str(exc) in ('PC-3 prefix continued after terminal', 'PC-3 replay did not reach a live stepped handoff'))):
                raise
            excluded.append(dict(world=world, type=type(exc).__name__, reason=str(exc)))
        if len(eligible) == required:
            break
    if len(eligible) != required:
        raise RuntimeError(f'Native preflight reserve exhausted: {prior}/{stream}/{phase}')
    return dict(prior=prior, stream=stream, phase=phase, required=required, eligible=eligible,
                excluded=excluded, preflight_wall=time.monotonic()-t)


def uniform_set(controller, world, stream, phase):
    # Historical v13/v15 target/action randomness recipe and v17/v18 selector recipe.
    base = BASE['P2']
    kind = 11 if phase == 'acq' else 21
    rng = np.random.default_rng(np.random.SeedSequence([controller, world, stream, 31, 20260828, 16]))
    return base._uniforms(controller, world, stream, kind), base._uniforms(controller, world, stream, kind+1), rng.random(HORIZON+1)


def choose(base, arm, provider, achieved, uniforms, step, ordinal, history, world, masks, pairs):
    tu, _, su = uniforms
    u = float(tu[step])
    if arm == 'U':
        assert provider is None
        unfinished = [t for t in base.TARGETS if not achieved[t]]
        return unfinished[min(int(u*len(unfinished)), len(unfinished)-1)] if unfinished else None, None
    if arm in ('ES', 'G') and not (arm == 'G' and ordinal == 0):
        target, challenge, _ = base._select_target(provider, achieved, u, 'ES', history, world, masks, pairs)
        return target, challenge
    if arm in SHARED_EDGE:
        candidates = RULES.common_frontier(provider=provider, targets=base.TARGETS, achieved=achieved,
            history=history, world=world, used_masks=masks, used_pairs=pairs, max_challenges=3)
        su = float(su[ordinal])
        if arm == 'Random':
            challenge = RULES.choose_random(candidates, su)
        elif arm == 'Uncertainty':
            challenge = RULES.choose_uncertainty(candidates, su)
        else:
            challenge = RULES.choose_es(candidates=candidates, provider=provider, targets=base.TARGETS,
                achieved=achieved, uniform=su, edge_index=base.v11._edge_index, target_provider=base.v11.TargetProvider)
        if challenge is not None:
            return challenge['probe_target'], challenge
    return provider.select(achieved, 0, u), None


class Lane:
    def __init__(self, base, handoff, arm, phase, data, history, uniforms, world):
        self.base, self.handoff, self.arm, self.phase = base, handoff, arm, phase
        graph = base.v11.GraphState.from_json(data) if arm != 'U' else None
        self.provider = base.v11.TargetProvider(graph, mutable=phase == 'acq') if graph is not None else None
        self.history, self.uniforms, self.world = history, uniforms, world
        self.selector = arm if phase == 'acq' or arm == 'U' else 'N'
        self.adapter = LiveObservableAdapter()
        self.achieved = base._achievement_state(handoff.achievements)
        self.hits = dict.fromkeys(base.TARGETS)
        self.order, self.challenges, self.decisions, self.updates = [], [], [], []
        self.masks, self.pairs = set(), set()
        self.pre_signature = base._decision_signature(self.provider) if self.selector in CHALLENGE_ARMS else ()
        self.step = self.age = self.window = 0
        self.previous, self.reward, self.done, self.terminal = -1, 0., False, False
        self.counts = dict.fromkeys(base.TARGETS, 0)
        self.stop = 'HORIZON'
        self.reselect()

    def reselect(self):
        self.target, challenge = choose(self.base, self.selector, self.provider, self.achieved, self.uniforms,
            self.step, len(self.decisions), self.history, self.world, self.masks, self.pairs)
        self.decisions.append([self.step, self.base._mask_key(self.achieved), self.target,
                               challenge['pair_key'] if challenge is not None else None])
        if challenge is not None:
            assert challenge['mask'] not in self.masks and challenge['pair_key'] not in self.pairs
            self.masks.add(challenge['mask'])
            self.pairs.add(challenge['pair_key'])
            self.challenges.append({**challenge, 'step':self.step, 'selection_index':len(self.decisions)-1})
        if self.target is None:
            self.done = True
            self.stop = 'ALL_TARGETS_COMPLETE'

    def inputs(self):
        return {k: v.numpy() for k, v in self.base._online_inputs(
            self.adapter.capture(self.handoff, prev_action=self.previous),
            target=self.target, age=float(np.float32(min(self.age, WINDOW)/WINDOW)),
            episode_boundary=self.step == 0).items()}

    def flush(self, reason):
        if self.provider is not None and self.provider.mutable:
            self.updates.append(dict(step=self.step, reason=reason, **self.provider.update()))

    def advance(self, cdf):
        action = min(int(np.searchsorted(cdf, self.uniforms[1][self.step], side='right')),16)
        _, reward, done, _ = self.handoff.step(action)
        self.reward += float(reward)
        self.previous = action
        self.counts[self.target] += 1
        self.age += 1
        self.window += 1
        self.step += 1
        self.achieved = self.base._achievement_state(self.handoff.achievements)
        new = [t for t in self.base.TARGETS if self.achieved[t] and self.hits[t] is None]
        for t in new:
            self.hits[t] = self.step
            if self.provider is not None:
                self.provider.observe_first_hit(t, tuple(self.order))
        self.order.extend(new)
        self.terminal = bool(done) or bool(self.handoff.terminal)
        if self.terminal:
            self.flush('terminal')
            self.stop = 'E_HIT' if self.achieved['E'] else 'TERMINAL'
            self.done = True
        else:
            timeout = self.window == WINDOW
            if timeout:
                self.flush('window')
            if timeout or self.target in new:
                self.age = self.window = 0
                self.reselect()
            if self.step == HORIZON:
                self.done, self.stop = True, 'HORIZON'
            if self.done:
                self.flush('nonterminal_end')

    def outcome(self):
        assert self.done and 0 < self.step <= HORIZON and sum(self.counts.values()) == self.step
        if self.selector in CHALLENGE_ARMS:
            moved = self.pre_signature != self.base._decision_signature(self.provider)
            for challenge in self.challenges:
                a, b = challenge['pair']
                first = self.hits[a] is not None or self.hits[b] is not None
                ordered = self.hits[a] is not None and self.hits[b] is not None and self.hits[a] < self.hits[b]
                entry = self.base._history_record(self.history, tuple(challenge['pair']))
                entry['attempts'] += 1
                entry['first_hit_yield'] += int(first)
                entry['discriminating_yield'] += int(ordered)
                entry['consecutive_zero_yield'] = 0 if ordered else entry['consecutive_zero_yield'] + 1
                if entry['consecutive_zero_yield'] >= 3:
                    entry['cooldown_until_world'] = self.world + 3
                    entry['consecutive_zero_yield'] = 0
                i, j = map(self.base.TARGETS.index, challenge['evidence_edge'])
                p_after = self.provider.graph.probability(i,j)
                crossed = challenge['evidence_edge_probability_before'] < .5 <= p_after
                if moved and ordered and crossed:
                    entry['retired'] = True
                challenge.update(first_hit=first, ordered_pair_yield=ordered, provider_moved=moved,
                                 evidence_edge_probability_after=p_after, crossed_half=crossed)
        depth = self.base._canonical_depth(self.achieved)
        return dict(step_count=self.step, stop_reason=self.stop, final_achievements=self.achieved,
            first_hit_steps=self.hits, first_hit_order=self.order, canonical_prefix_depth=depth,
            R=depth/5, Q=sum(self.achieved.values())/5, E_hit=self.achieved['E'], full_chain=depth==5,
            native_return=self.reward, target_action_counts=self.counts, optimizer_steps=0,
            decisions=self.decisions, updates=self.updates, challenges=self.challenges)


def stack(rows):
    return {k:np.concatenate([x[k] for x in rows], axis=1) for k in rows[0]} if rows else {}


def worker(pipe):
    groups = []
    try:
        while True:
            kind, data = pipe.recv()
            if kind == 'stop':
                break
            if kind == 'qualify':
                pipe.send(('ok', qualify(data)))
                continue
            if kind == 'start':
                assert not groups
                for job in data:
                    prior, controller, stream, phase, start, before, history = job
                    base = BASE[prior]
                    lanes, handoffs = [], []
                    init = time.monotonic()
                    groups.append((job, lanes, handoffs, [0.]))
                    prefix, world = start['prefix'], start['world']
                    for ordinal, arm in enumerate(ACQ if phase == 'acq' else EVAL):
                        hands = replay_prefix(world, prefix, ordinal=ordinal)
                        handoffs.append(hands)
                        assert_equal_handoff(handoffs[0], hands)
                    assert start_digest(handoffs[0], prefix) == start['digest']
                    uniforms = uniform_set(controller, world, stream, phase)
                    for arm, hands in zip(ACQ if phase == 'acq' else EVAL, handoffs):
                        lanes.append(Lane(base, hands, arm, phase, before.get(arm),
                                          history.get(arm, {}), uniforms, world))
                    groups[-1][3][0] = time.monotonic() - init
            elif kind == 'advance':
                active = [lane for _, lanes, _, _ in groups for lane in lanes if not lane.done]
                assert data.shape == (len(active), 17)
                cdf = data.cumsum(axis=1, dtype=np.float64)
                for lane, thresholds in zip(active, cdf):
                    lane.advance(thresholds)
            elif kind == 'finish':
                results = []
                for job, lanes, handoffs, init in groups:
                    prior, controller, stream, phase, start, before, history = job
                    after = {lane.arm:lane.provider.graph.to_json() for lane in lanes if lane.provider is not None}
                    results.append(dict(schema=SCHEMA, identity=[prior,controller,stream,start['world']],
                        phase=phase, start_digest=start['digest'], prefix_size=len(start['prefix']),
                        before=before, after=after, history=history, init_wall=init[0],
                        arms={lane.arm:lane.outcome() for lane in lanes}))
                    for hands in handoffs:
                        hands.close()
                groups.clear()
                pipe.send(('ok', results))
                continue
            else:
                raise ValueError(kind)
            pool = [lane for _, lanes, _, _ in groups for lane in lanes]
            indices = [i for i, lane in enumerate(pool) if not lane.done]
            pipe.send(('ok', (len(pool), indices, stack([pool[i].inputs() for i in indices]))))
    except EOFError:
        pass
    except BaseException:
        pipe.send(('error', traceback.format_exc()))
    finally:
        for _, _, handoffs, _ in groups:
            for hands in handoffs:
                hands.close()
        pipe.close()


def recv(connection):
    status, data = connection.recv()
    if status != 'ok':
        raise RuntimeError(data)
    return data


class Pool:
    def __init__(self, size):
        ctx = mp.get_context('fork')
        self.pipes, self.workers = [], []
        for _ in range(size):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(child,), daemon=True)
            proc.start()
            child.close()
            self.pipes.append(parent)
            self.workers.append(proc)

    def close(self):
        for pipe, proc in zip(self.pipes, self.workers):
            if proc.is_alive():
                pipe.send(('stop', None))
            pipe.close()
        for proc in self.workers:
            proc.join(timeout=4)
            if proc.is_alive():
                proc.terminate()
                proc.join()

    def admit(self, smoke):
        tasks = [(p,s,k,smoke) for p,s in CONTEXTS for k in ('acq','eval')]
        rows = []
        for offset in range(0, len(tasks), len(self.pipes)):
            chunk = tasks[offset:offset+len(self.pipes)]
            for args, pipe in zip(chunk, self.pipes):
                pipe.send(('qualify', args))
            rows.extend(recv(pipe) for pipe in self.pipes[:len(chunk)])
        return rows

    @torch.inference_mode()
    def batch(self, model, jobs):
        t = time.monotonic()
        groups = [[] for _ in range(min(len(jobs), len(self.pipes)))]
        active = self.pipes[:len(groups)]
        for i, job in enumerate(jobs):
            groups[i % len(groups)].append(job)
        for pipe, chunk in zip(active, groups):
            pipe.send(('start', chunk))
        packets = [recv(pipe) for pipe in active]
        offsets = np.cumsum([0,*[p[0] for p in packets[:-1]]])
        hidden = model.initial_hidden(sum(p[0] for p in packets), device='cuda')
        init_wall = time.monotonic()-t
        n_actions = n_steps = 0
        while any(packet[1] for packet in packets):
            pieces = [(pipe, packet, offset) for pipe, packet, offset in zip(active, packets, offsets) if packet[1]]
            indices = [int(offset)+i for _, packet, offset in pieces for i in packet[1]]
            index = torch.as_tensor(indices, dtype=torch.long, device='cuda')
            batch = stack([piece[1][2] for piece in pieces])
            out = model(**{k:torch.from_numpy(v).to('cuda') for k,v in batch.items()}, hidden=hidden[index])
            logits = out['policy_logits'][0]
            health = torch.stack([torch.isfinite(out['final_hidden']).all(), torch.isfinite(out['value']).all(),
                                  torch.isfinite(logits).all()])
            probabilities = logits.softmax(-1)
            hidden[index] = out['final_hidden']
            probs = probabilities.cpu().numpy()
            if not health.cpu().numpy().all() or not np.allclose(probs.sum(axis=1), 1., rtol=1e-6, atol=1e-6):
                raise RuntimeError('Nonfinite/invalid frozen policy mass')
            begin = 0
            for pipe, packet, _ in pieces:
                end = begin + len(packet[1])
                pipe.send(('advance', probs[begin:end]))
                begin = end
            packets = [(recv(pipe) if packet[1] else packet) for pipe, packet in zip(active, packets)]
            n_actions += len(indices)
            n_steps += 1
        for pipe in active:
            pipe.send(('finish', None))
        rows = [row for pipe in active for row in recv(pipe)]
        wall = time.monotonic()-t
        assert n_actions == sum(arm['step_count'] for row in rows for arm in row['arms'].values())
        return rows, dict(environment_actions=n_actions, inference_iterations=n_steps, wall=wall,
            init_wall=init_wall, actions_per_second=n_actions/wall, mean_batch=n_actions/n_steps,
            cuda_peak_allocated=torch.cuda.max_memory_allocated())


def verify_smoke(model, controller, data):
    """Historical scalar N/ES vs live batched path on one admitted engineering map."""
    prior, _, stream, world = data['identity']
    base = BASE[prior]
    qualification = data['start']
    tu, au, _ = uniform_set(controller, world, stream, 'acq')
    for ordinal, arm in enumerate(('N', 'ES')):
        handoff = replay_prefix(world, qualification['prefix'], ordinal=ordinal)
        assert start_digest(handoff, qualification['prefix']) == qualification['digest']
        graph = base.v11.GraphState.from_json(data['before'][arm])
        history = {}
        try:
            ref = base._run_arm(model=model, handoff=handoff, provider=base.v11.TargetProvider(graph, mutable=True),
                device=torch.device('cuda'), target_uniforms=tu, action_uniforms=au, mode=arm, world=world,
                es_history=history if arm == 'ES' else None)
        finally:
            handoff.close()
        actual = data['arms'][arm]
        for field in ('step_count','stop_reason','final_achievements','first_hit_steps','first_hit_order',
                      'native_return','target_action_counts','optimizer_steps'):
            assert actual[field] == ref[field], (prior, world, arm, field, actual[field], ref[field])
        assert graph.to_json() == data['after'][arm]
        if arm == 'ES':
            assert history == data['history'][arm]


def run(root, bank, pool, controllers, smoke):
    start = time.monotonic()
    bank = {(b['prior'],b['stream'],b['phase']):b['eligible'] for b in bank}
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.28)
    for controller in controllers:
        base = BASE['P2']
        checkpoint = base._checkpoint(controller)
        model_id = {'path':str(checkpoint),'sha256':sha(checkpoint)}
        model = base._final_checkpoint_model(checkpoint=checkpoint, controller_seed=controller, device=torch.device('cuda')).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        versions = tuple(p._version for p in model.parameters())
        croot = root/str(controller)
        save(croot/'model.json',model_id)
        graphs = {(p,s):{a:BASE[p]._initial_corrupt_graph().to_json() for a in ACQ if a != 'U'} for p,s in CONTEXTS}
        histories = {(p,s):{a:{} for a in CHALLENGE_ARMS} for p,s in CONTEXTS}
        orders = {k:[] for k in CONTEXTS}
        for phase, width in [('acq',1),('eval',3)]:
            if phase == 'eval':
                for p,s in CONTEXTS:
                    base = BASE[p]
                    assert len(orders[p,s]) == len(bank[p,s,'acq'])
                    graphs[p,s]['SEA-A'] = SEA.recover_graph_from_orders(orders[p,s], base.v11).to_json()
                    signatures = {a:base._decision_signature(base.v11.TargetProvider(base.v11.GraphState.from_json(g), mutable=False))
                                  for a,g in graphs[p,s].items()}
                    save(croot/f'{p}_{s}'/'freeze.json',dict(graphs=graphs[p,s], history=histories[p,s],
                         signatures=signatures, sea_inputs='N public first-hit orders only'))
            count = len(bank['P1',301,phase])
            for offset in range(0,count,width):
                jobs, old = [], []
                batch_start = time.monotonic()
                for p,s in CONTEXTS:
                    for entry in bank[p,s,phase][offset:offset+width]:
                        path = croot/f'{p}_{s}'/f'{phase}_{entry["world"]}.json'
                        if path.exists():
                            row=read(path)
                            assert row['identity'] == [p,controller,s,entry['world']] and row['phase']==phase
                            assert row['start_digest']==entry['digest'] and row['model']==model_id and row['before']==graphs[p,s]
                            old.append(row)
                        else:
                            jobs.append((p,controller,s,phase,entry,graphs[p,s],histories[p,s]))
                if jobs:
                    rows, cost = pool.batch(model,jobs)
                else:
                    rows, cost = [], None
                for row in rows+old:
                    p, c, s, world = row['identity']
                    assert c==controller and row['before']==graphs[p,s] and 'U' not in row['after']
                    if phase=='acq':
                        graphs[p,s] = row['after']
                        histories[p,s] = row['history']
                        orders[p,s].append(row['arms']['N']['first_hit_order'])
                    else:
                        assert row['before']==row['after']
                        assert all(not a['challenges'] and not a['updates'] for a in row['arms'].values())
                    if row in rows:
                        row['model']=model_id
                        row['batch_id']=[controller,phase,offset]
                        save(croot/f'{p}_{s}'/f'{phase}_{world}.json',row)
                    if smoke and phase=='acq' and offset==0 and s==301:
                        entry = bank[p,s,phase][offset]
                        verify_smoke(model,controller,{**row,'start':entry})
                assert versions == tuple(p._version for p in model.parameters())
                if cost is not None:
                    msg = dict(controller=controller,phase=phase,offset=offset,rows=len(rows),**cost,
                               end_to_end_wall=time.monotonic()-batch_start,elapsed=time.monotonic()-start)
                    save(croot/'timing'/f'{phase}_{offset:03}.json',msg)
                    print(json.dumps(msg),flush=True)
        save(croot/'complete.json',{'controller':controller,'elapsed':time.monotonic()-start,
                                   'smoke':smoke,'acq_rows':count*0+len(bank['P1',301,'acq'])*4,
                                   'eval_rows':len(bank['P1',301,'eval'])*4})
        del model
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--admit-only', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ensure_sources()
    root = args.root/('smoke' if args.smoke else 'formal')
    source_paths = [__file__, HERE/'PROTOCOL.md', RULES.__file__, SEA.__file__,
                    *[p for b in BASE.values() for p in (b.__file__,b.v11.__file__)]]
    provenance = dict(schema=SCHEMA,sources={str(x):sha(x) for x in dict.fromkeys(map(str, source_paths))},
                      cores=sorted(os.sched_getaffinity(0)),torch=torch.__version__)
    if (root/'provenance.json').exists():
        assert read(root/'provenance.json')==provenance
    else:
        save(root/'provenance.json',provenance)
    pool = Pool(args.workers)
    try:
        path = root/'native_bank.json'
        if not path.exists():
            bank = pool.admit(args.smoke)
            save(path,bank)
        else:
            bank = read(path)
        print(json.dumps({'bank_ready':True,'smoke':args.smoke,'per_context_phase':[
            [r['prior'],r['stream'],r['phase'],len(r['eligible']),len(r['excluded']),r['preflight_wall']] for r in bank]}),flush=True)
        if not args.admit_only:
            if not args.smoke:
                assert (args.root/'smoke'/'passed.json').exists()
            run(root,bank,pool,CONTROLLERS[:1] if args.smoke else CONTROLLERS,args.smoke)
            save(root/'passed.json',{'status':'COMPLETE','smoke':args.smoke})
    finally:
        pool.close()


if __name__ == '__main__':
    main()
