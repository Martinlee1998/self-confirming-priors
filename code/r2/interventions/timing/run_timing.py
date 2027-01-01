"""Paired P2 history forks and per-world challenge caps for frozen controllers."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile

PPO = tuple(range(2026081911, 2026081915))
BC = tuple(range(29001103, 29001107))
STREAMS = (301, 302)
RULES = {'P2': ('ES', 'G'), 'CD': ('ES', 'G', 'Delay2'), 'DE': ('ES', 'G', 'Delay3')}
SCHEMA = 'five-timing-v1'


def variants(prior):
    return tuple(name + suffix for name in RULES[prior] for suffix in ('', '_one'))


def budget_choice(provider, achieved, name, history, world, masks, pairs, ordinal,
                  ordinary_u, challenge_u):
    """Cap the count of challenges, not requests, hits or available query slots."""
    from selectors_r2 import choose
    base = name.removesuffix('_one')
    exhausted = base != name and bool(pairs)
    target, challenge, audit = choose(provider, achieved, 'N' if exhausted else base,
        history, world, masks, pairs, ordinal, ordinary_u, challenge_u)
    if exhausted:
        assert challenge is None
        audit['reason'] = 'cap_one'
    return target, challenge, audit


def active(g):
    # C blocks B at world entry.
    return g['alpha'][11] > g['beta'][11]


class Reference:
    def __init__(self, archive, actor):
        self.archive, self.actor = archive, actor
        self.prefix = ('code/r2/five/' if actor in PPO else '') + f'results/formal/full/{actor}/'
        self.bank = self.read('bank.json')
        self.metadata = self.read('model.json')
        done = self.read('complete.json')
        assert done['actor'] == actor and not done['smoke'] and done['suite'] == 'full'
        assert done['acquisition'] == 40 and done['evaluation'] == 100
        protocol = self.read('protocol.json')
        assert (protocol['width'], protocol['window'], protocol['horizon']) == (32, 1000, 10000)
        for s in STREAMS:
            bank = self.bank[f'P2_{s}']
            assert len(bank['acq']) == 40 and len(bank['eval']) == 100
            assert len({e['world'] for phase in ('acq', 'eval') for e in bank[phase]}) == 140
            assert bank == self.bank[f'CD_{s}'] == self.bank[f'DE_{s}']

    def read(self, key):
        return json.loads(self.archive.read(self.prefix + key))

    def fetch(self, p, s, phase, ordinal):
        entry = self.bank[f'{p}_{s}'][phase][ordinal-1]
        w = entry['world']
        old = self.read(f'{p}_{s}/{phase}_{w}.json')
        assert old['identity'] == [p, self.actor, s, w] and old['ordinal'] == ordinal
        assert old['start_digest'] == entry['digest'] and old['phase'] == phase
        return entry, old


def check_replay(row, old, arms):
    for key in ('identity', 'phase', 'ordinal', 'start_digest'):
        assert row[key] == old[key], (row['identity'], key)
    for arm in arms:
        for key in ('before', 'previous_history', 'after', 'history'):
            assert row[key][arm] == old[key][arm], (row['identity'], row['phase'], arm, key)
        left, right = row['arms'][arm], old['arms'][arm]
        for key in left.keys() | right.keys():
            assert left[key] == right[key], (row['identity'], row['phase'], arm, key)


def batch(args, five, pool, model, items):
    """One item per matched world. A graph never advances across a batch."""
    start = time.monotonic()
    jobs = []
    for entry, old, before, history, path in items:
        p, fit, s, w = old['identity']
        assert w == entry['world'] and fit == args.actor
        for arm, g in before.items():
            jobs.append(('full', fit, p, s, old['phase'], old['ordinal'], entry, arm, g, history[arm]))
    assert 1 <= len(jobs) <= 32
    original_versions = tuple(t._version for t in model.parameters())
    results = iter(pool.batch(model, jobs))
    assert original_versions == tuple(t._version for t in model.parameters())
    # Work in the same JSON representation as archived controls, including pairs.
    rows = []
    for entry, old, before, history, path in items:
        row = dict(schema=SCHEMA, mode=args.mode, identity=old['identity'], phase=old['phase'],
                   ordinal=old['ordinal'], start_digest=entry['digest'], before=before,
                   previous_history=history, arms={}, after={}, history={})
        for name in before:
            out = next(results)
            assert out['arm'] == name
            row['arms'][name] = out['outcome']
            row['after'][name] = out['graph']
            row['history'][name] = out['history']
        row = json.loads(json.dumps(row, allow_nan=False))
        check_replay(row, old, ('ES',) if args.mode == 'fork' else RULES[old['identity'][0]])
        if args.mode == 'fork' and old['arms']['ES']['decisions'][0][3] is None:
            # G's first audit reason is "delay" even if ES has no eligible pair.
            for key in ('actions', 'decisions', 'first_hit_steps'):
                assert row['arms']['ES'][key] == row['arms']['G'][key], (row['identity'], key)
        if row['phase'] == 'eval':
            assert row['after'] == row['before'] and row['history'] == row['previous_history']
            assert not any(o['challenges'] or o['updates'] for o in row['arms'].values())
        rows.append(row)
    assert next(results, None) is None
    for item, row in zip(items, rows, strict=True):
        five.m.save(item[-1], row)
    elapsed = time.monotonic() - start
    steps = sum(o['step_count'] for row in rows for o in row['arms'].values())
    print(json.dumps(dict(mode=args.mode, actor=args.actor, phase=rows[0]['phase'],
          last=rows[-1]['ordinal'], lanes=len(jobs), steps=steps,
          seconds=round(elapsed, 2), actions_per_second=round(steps/elapsed, 1))), flush=True)
    return rows


def existing(args, five, item):
    entry, old, before, previous, path = item
    if not path.exists():
        return None
    row = five.m.read(path)
    assert row['schema'] == SCHEMA and row['mode'] == args.mode
    assert row['before'] == before and row['previous_history'] == previous
    check_replay(row, old, ('ES',) if args.mode == 'fork' else RULES[old['identity'][0]])
    return row


def fork(args, five, source, pool, model):
    todo = []
    counts = {}
    for s in STREAMS:
        n = 0
        for index in range(1, 1 + (4 if args.smoke else 40)):
            entry, old = source.fetch('P2', s, 'acq', index)
            g, h = old['before']['ES'], old['previous_history']['ES']
            if not active(g):
                assert index > 8
                continue
            assert index == n + 1
            n += 1
            path = args.root / f'P2_{s}' / f"acq_{entry['world']}.json"
            item = entry, old, dict(ES=g, G=g), dict(ES=h, G=h), path
            if existing(args, five, item) is None:
                todo.append(item)
        counts[str(s)] = n
    for start in range(0, len(todo), 16):
        batch(args, five, pool, model, todo[start:start+16])
    return dict(active_per_stream=counts, acquisition_lanes=2*sum(counts.values()), evaluation_lanes=0)


def panel(args, five, source, pool, model):
    keys = [(p, s) for p in RULES for s in STREAMS]
    graphs = {(p, s): {a: five.initial(five.base_for(p).v11, p, a) for a in variants(p)}
              for p, s in keys}
    histories = {key: {a: {} for a in graphs[key]} for key in keys}
    counts = {'acq': 4 if args.smoke else 40, 'eval': 1 if args.smoke else 100}
    for phase, size in counts.items():
        for index in range(1, size+1):
            todo = []
            saved = []
            for p, s in keys:
                entry, old = source.fetch(p, s, phase, index)
                path = args.root / f'{p}_{s}' / f"{phase}_{entry['world']}.json"
                item = entry, old, graphs[p, s], histories[p, s], path
                present = existing(args, five, item)
                if present is None:
                    todo.append(item)
                else:
                    saved.append(present)
            fresh = batch(args, five, pool, model, todo) if todo else []
            if phase == 'acq':
                for row in saved + fresh:
                    p, _, s, _ = row['identity']
                    graphs[p,s], histories[p,s] = row['after'], row['history']
    width = sum(len(variants(p)) for p, s in keys)
    return dict(worlds=counts, acquisition_lanes=width*counts['acq'],
                evaluation_lanes=width*counts['eval'])


def run(args):
    import fcntl
    os.environ['MEND_EXPERIMENT_ROOT'] = str(args.runtime.resolve(strict=True))
    sys.path.insert(0, str(args.five.resolve(strict=True)))
    import five
    if args.actor in BC:
        sys.path.insert(0, str(args.bc_code.resolve(strict=True)))
        from evaluate_bc import load_actor
        five.d.load_actor = lambda actor: load_actor(args.bc_models, actor)
    assert five.WIDTH == 32 and five.m.WINDOW == 1000 and five.m.HORIZON == 10000
    five.setup()
    five.choose = budget_choice
    five.m.worker = five.worker
    five.m.CHALLENGE_ARMS = tuple(sorted(set(a for p in RULES for a in variants(p))))
    args.root = args.out.resolve() / ('smoke' if args.smoke else 'formal') / args.mode / str(args.actor)
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # The inherited pool forks CPU workers. Initialize CUDA only afterwards.
        with closing(five.Pool(args.workers)) as pool, ZipFile(args.records) as z:
            source = Reference(z, args.actor)
            model, info = five.d.load_actor(args.actor)
            assert all(info[k] == source.metadata[k] for k in ('actor', 'role', 'sha256'))
            receipt = dict(schema=SCHEMA, mode=args.mode, smoke=args.smoke, actor=args.actor,
                width=32, workers=args.workers, torch=five.torch.__version__,
                device=five.torch.cuda.get_device_name(), model={k: info[k] for k in ('actor','role','sha256')},
                runner=five.m.sha(Path(__file__).resolve()),
                engines={name: five.m.sha(args.five/name)
                         for name in ('five.py', 'fixed.py', 'selectors_r2.py')})
            file = args.root/'protocol.json'
            if file.exists():
                assert five.m.read(file) == receipt, 'Use a new output directory for a different protocol'
            else:
                five.m.save(file, receipt)
            summary = (fork if args.mode == 'fork' else panel)(args, five, source, pool, model)
            done = dict(**summary, mode=args.mode, actor=args.actor, smoke=args.smoke)
            five.m.save(args.root / 'complete.json', done)
            print(json.dumps(done), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('runtime', 'five', 'records', 'out', 'bc-code', 'bc-models'):
        parser.add_argument('--' + name, type=Path, required=not name.startswith('bc-'))
    parser.add_argument('--actor', type=int, required=True, choices=PPO+BC)
    parser.add_argument('--workers', type=int, choices=range(0,17), default=4)
    parser.add_argument('--mode', choices=('fork','panel'), required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Do not use optimized mode.')
    if args.actor in BC and (args.mode != 'panel' or not args.bc_models or not args.bc_code):
        parser.error('BC: use panel mode, --bc-models and --bc-code.')
    run(args)


if __name__ == '__main__':
    main()
