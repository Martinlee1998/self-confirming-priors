"""Paired five-target rollouts on original or MC20 maps with 32-row inference."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import time
import traceback

from fixed import d, m, MC, WIDTH, fixed_policy, serial, setup, torch, np
from selectors_r2 import CONTROLS, DEPTH, LEGACY, SELECTORS, choose, initial, specifications

SCHEMA = 'neucom-r2-five-v1'
SUITES = ('study2', 'study4', 'mc20', 'deep', 'full')


def base_for(prior):
    return m.BASE['P1' if prior == 'P1' else 'P2']


def uniforms(suite, prior, actor, world, stream, phase):
    if suite not in ('study2', 'study4'):
        return m.uniform_set(actor, world, stream, phase)
    base = base_for(prior)
    source = base.v11 if suite == 'study2' else base
    kind = 11 if phase == 'acq' else 21
    return (source._uniforms(actor, world, stream, kind),
            source._uniforms(actor, world, stream, kind+1),
            m.uniform_set(actor, world, stream, phase)[2])


class Lane(m.Lane):
    def __init__(self, *args):
        self.audit, self.actions = [], []
        super().__init__(*args)

    def reselect(self):
        index = len(self.decisions)
        step_u = float(self.uniforms[0][self.step])
        decision_u = float(self.uniforms[2][index])
        target, challenge, audit = choose(self.provider, self.achieved, self.selector,
            self.history, self.world, self.masks, self.pairs, index, step_u, decision_u)
        self.target = target
        self.audit.append(audit)
        self.decisions.append([self.step, self.base._mask_key(self.achieved), target,
                               challenge['pair_key'] if challenge else None])
        if challenge:
            assert challenge['mask'] not in self.masks and challenge['pair_key'] not in self.pairs
            self.masks.add(challenge['mask'])
            self.pairs.add(challenge['pair_key'])
            self.challenges.append(dict(challenge, step=self.step, selection_index=index))
        if target is None:
            self.done, self.stop = True, 'ALL_TARGETS_COMPLETE'

    def advance(self, cdf):
        super().advance(cdf)
        self.actions.append(self.previous)

    def outcome(self):
        outcome = super().outcome()
        assert self.step == len(self.actions)
        outcome.update(query_audit=self.audit, actions=self.actions)
        return outcome


def prepare(job):
    suite, actor, prior, stream, phase, ordinal, record, arm, before, prev = job
    world = record['world']
    handoff = m.replay_prefix(world, record['prefix'], ordinal=0)
    try:
        assert m.start_digest(handoff, record['prefix']) == record['digest']
        draws = uniforms(suite, prior, actor, world, stream, phase)
        # The cooldown clock counts admitted worlds, never skipped candidate IDs.
        return Lane(base_for(prior), handoff, arm, phase, before, copy.deepcopy(prev), draws, ordinal)
    except BaseException:
        handoff.close()
        raise


def finish(lane):
    outcome = lane.outcome()
    assert not any(lane.provider.graph.pending_counter + lane.provider.graph.pending_positive)
    return dict(arm=lane.arm, outcome=outcome, graph=lane.provider.graph.to_json(),
                history=lane.history)


def admit_world(world):
    prefix = m.plan_prefix(world)
    hands = m.replay_prefix(world, prefix, ordinal=0)
    try:
        return dict(world=world, prefix=list(prefix), digest=m.start_digest(hands, prefix))
    finally:
        hands.close()


def worker(pipe):
    lanes = []
    try:
        while True:
            kind, data = pipe.recv()
            if kind == 'stop':
                break
            if kind == 'admit':
                pipe.send(('ok', [admit_world(w) for w in data]))
                continue
            if kind == 'start':
                assert not lanes
                for job in data:
                    lanes.append(prepare(job))
            elif kind == 'advance':
                cdfs = data.cumsum(axis=1, dtype=np.float64)
                assert len(cdfs) == len(active)
                for i, cdf in zip(active, cdfs):
                    lanes[i].advance(cdf)
            elif kind == 'finish':
                result = [finish(lane) for lane in lanes]
                for lane in lanes:
                    lane.handoff.close()
                lanes.clear()
                pipe.send(('ok', result))
                continue
            else:
                raise ValueError(kind)
            active = [i for i, lane in enumerate(lanes) if not lane.done]
            pipe.send(('ok', (active, m.stack([lanes[i].inputs() for i in active]))))
    except EOFError:
        pass
    except BaseException:
        pipe.send(('error', traceback.format_exc()))
    finally:
        for lane in lanes:
            lane.handoff.close()
        pipe.close()


class Pool(m.Pool):
    def admit_many(self, ids):
        if not self.pipes:
            return {w: admit_world(w) for w in ids}
        for i, pipe in enumerate(self.pipes):
            pipe.send(('admit', ids[i::len(self.pipes)]))
        return {row['world']: row for pipe in self.pipes for row in m.recv(pipe)}

    @torch.inference_mode()
    def batch(self, model, jobs):
        if not self.pipes:
            lanes = []
            try:
                for job in jobs:
                    lanes.append(prepare(job))
                serial(model, lanes)
                return [finish(lane) for lane in lanes]
            finally:
                for lane in lanes:
                    lane.handoff.close()
        pipes = self.pipes[:len(jobs)]
        slots = [list(range(i, len(jobs), len(pipes))) for i in range(len(pipes))]
        for pipe, ix in zip(pipes, slots):
            pipe.send(('start', [jobs[k] for k in ix]))
        hidden = model.initial_hidden(len(jobs), device='cuda')
        live = list(range(len(pipes)))
        while live:
            packets = {i: m.recv(pipes[i]) for i in live}
            live = [i for i in live if packets[i][0]]
            if not live:
                break
            ix = [slots[i][j] for i in live for j in packets[i][0]]
            x = m.stack([packets[i][1] for i in live])
            probabilities = fixed_policy(model, x, hidden, ix)
            left = 0
            for i in live:
                right = left + len(packets[i][0])
                pipes[i].send(('advance', probabilities[left:right]))
                left = right
        for pipe in pipes:
            pipe.send(('finish', None))
        result = [None] * len(jobs)
        for pipe, ix in zip(pipes, slots):
            for k, row in zip(ix, m.recv(pipe), strict=True):
                result[k] = row
        return result


def bank_for(args, pool):
    historical = args.suite in ('study2', 'study4')
    priors = {'deep': ('CD', 'DE'), 'full': ('P1', 'P2', 'CD', 'DE')}.get(args.suite, ('P1', 'P2'))
    streams = (0, 1) if historical else (301, 302)
    if args.smoke:
        priors, streams = (('CD',) if args.suite == 'deep' else ('P2',)), streams[:1]
    keys = [(p, s) for p in priors for s in streams]
    path = args.root / 'bank.json'
    if path.exists():
        return keys, m.read(path)
    if historical:
        ranges = {}
        for p in priors:
            base = base_for(p)
            for phase, full in [('acq', 'acquisition'), ('eval', 'evaluation')]:
                ids = base.v11._worlds(p, full) if args.suite == 'study2' else base._worlds(full)
                ranges[p, phase] = ids[:1] if args.smoke else ids
        admitted = pool.admit_many(sorted({w for data in ranges.values() for w in data}))
        bank = {f'{p}_{s}': {k: [admitted[w] for w in ranges[p,k]] for k in ('acq','eval')}
                for p,s in keys}
    else:
        src = m.read(MC / ('smoke' if args.smoke else 'formal') / 'native_bank.json')
        table = {(row['prior'], row['stream'], row['phase']): row['eligible'] for row in src}
        bank = {f'{p}_{s}': {k: table['P1' if p=='P1' else 'P2',s,k][:(1 if args.smoke else None)]
                             for k in ('acq','eval')} for p,s in keys}
    m.save(path, bank)
    return keys, bank


def profile(args):
    return dict(schema=SCHEMA, actor=args.actor, suite=args.suite, width=WIDTH, smoke=args.smoke,
                scripts={name: m.sha(Path(__file__).resolve().parent / name)
                         for name in ('five.py', 'fixed.py', 'selectors_r2.py')},
                torch=torch.__version__, device=torch.cuda.get_device_name(),
                horizon=m.HORIZON, window=m.WINDOW, delay_unit='scheduler_query',
                memory_clock='admitted_world', draw='selector ordinal; legacy selector and ordinary by step')


def run(args, pool):
    settings = profile(args)
    path = args.root / 'protocol.json'
    if path.exists():
        if m.read(path) != settings:
            raise RuntimeError('Mismatched experiment profile; choose a fresh output directory')
    else:
        m.save(path, settings)
    keys, bank = bank_for(args, pool)
    actor = args.actor
    model, identity = d.load_actor(actor)
    versions = tuple(p._version for p in model.parameters())
    path = args.root / 'model.json'
    if path.exists():
        assert m.read(path) == identity
    else:
        m.save(path, identity)
    graphs, histories = {}, {}
    for p, s in keys:
        arms = specifications(args.suite, p, actor in m.CONTROLLERS)
        graphs[p,s] = {a: initial(base_for(p).v11, p, a) for a in arms}
        histories[p,s] = {a: {} for a in arms}
    for phase in ('acq', 'eval'):
        expected = 1 if args.smoke else 40 if phase == 'acq' else 100
        if phase == 'eval':
            for p,s in keys:
                for a in ('O', 'F'):
                    graphs[p,s][a] = initial(base_for(p).v11, p, a)
                    histories[p,s][a] = {}
                signatures = {a: base_for(p)._decision_signature(base_for(p).v11.TargetProvider(
                    base_for(p).v11.GraphState.from_json(g), mutable=False)) for a, g in graphs[p,s].items()}
                fixed = dict(graphs=graphs[p,s], history=histories[p,s], signatures=signatures)
                path = args.root / f'{p}_{s}' / 'freeze.json'
                if path.exists():
                    assert m.read(path) == json.loads(json.dumps(fixed))
                else:
                    m.save(path, fixed)
        for p,s in keys:
            assert len(bank[f'{p}_{s}'][phase]) == expected
        width = 1 if phase == 'acq' else args.eval_width
        for offset in range(0, expected, width):
            t = time.monotonic()
            jobs, rows = [], []
            for p, s in keys:
                folder = args.root / f'{p}_{s}'
                for i in range(offset, min(expected, offset+width)):
                    entry = bank[f'{p}_{s}'][phase][i]
                    path = folder / f'{phase}_{entry["world"]}.json'
                    ident = [p, actor, s, entry['world']]
                    if path.exists():
                        row = m.read(path)
                        assert row['identity'] == ident and row['before'] == graphs[p,s]
                        assert row['phase'] == phase and row['start_digest'] == entry['digest']
                        assert row['ordinal'] == i+1 and row['previous_history'] == histories[p,s]
                        if phase == 'acq':
                            graphs[p,s], histories[p,s] = row['after'], row['history']
                        continue
                    rows.append((p,s,path,ident,entry,i+1))
                    for arm, graph in graphs[p,s].items():
                        jobs.append((args.suite,actor,p,s,phase,i+1,entry,arm,graph,histories[p,s][arm]))
            if not jobs:
                continue
            results = pool.batch(model, jobs)
            assert len(results) == len(jobs)
            assert versions == tuple(p._version for p in model.parameters())
            iterator = iter(results)
            actions = 0
            for p,s,path,ident,entry,ordinal in rows:
                before = graphs[p,s]
                outcomes, after, hist = {}, {}, {}
                for arm in before:
                    r = next(iterator)
                    assert r['arm'] == arm
                    outcomes[arm], after[arm], hist[arm] = r['outcome'], r['graph'], r['history']
                    actions += r['outcome']['step_count']
                if phase == 'eval':
                    assert before == after and hist == histories[p,s]
                    assert all(not a['challenges'] and not a['updates'] for a in outcomes.values())
                row = dict(schema=SCHEMA, identity=ident, phase=phase, ordinal=ordinal,
                           start_digest=entry['digest'], before=before, after=after,
                           previous_history=histories[p,s], history=hist, arms=outcomes)
                m.save(path, row)
                if phase == 'acq':
                    graphs[p,s], histories[p,s] = after, hist
            assert next(iterator, None) is None
            elapsed = time.monotonic() - t
            print(json.dumps(dict(phase=phase, offset=offset, rows=len(rows), lanes=len(jobs),
                  actions=actions, wall=round(elapsed, 3), aps=round(actions/elapsed, 1),
                  cuda_peak_bytes=torch.cuda.max_memory_allocated())), flush=True)
    m.save(args.root / 'complete.json', dict(actor=actor, suite=args.suite, smoke=args.smoke,
                                          contexts=keys, acquisition=1 if args.smoke else 40,
                                          evaluation=1 if args.smoke else 100))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actor', type=int, required=True, choices=d.ACTORS)
    parser.add_argument('--suite', choices=SUITES, required=True)
    parser.add_argument('--workers', type=int, default=3, choices=range(0, 25))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--eval-width', type=int, default=2, choices=range(1, 9))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run with validation checks enabled')
    if args.suite in ('study2','study4') and args.actor not in m.CONTROLLERS:
        parser.error('Original banks require an original controller')
    args.root = args.out.resolve() / ('smoke' if args.smoke else 'formal') / args.suite / str(args.actor)
    args.root.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (args.root / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        setup()
        m.worker = worker
        m.CHALLENGE_ARMS = tuple(set(DEPTH + SELECTORS + LEGACY) - set(CONTROLS))
        pool = Pool(args.workers)
        try:
            run(args, pool)
        finally:
            pool.close()


if __name__ == '__main__':
    main()
