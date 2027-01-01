"""Replace only the request immediately after reaching B on a B against C probe."""
from __future__ import annotations

import argparse
from contextlib import closing
import fcntl
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile
from run_timing import BC, PPO, STREAMS, Reference, check_replay

ARMS = ('ES','G')
LANES = tuple(n + suffix for n in ARMS for suffix in ('','_next'))
SCHEMA = 'five-next-v1'


def install(five):
    class Next(five.Lane):
        def reselect(self):
            saved = self.selector
            self.selector = saved.removesuffix('_next')
            intervene = (saved.endswith('_next') and bool(self.decisions) and
                         self.decisions[-1][2:] == ['B', 'B|C'] and
                         self.achieved['B'] and not self.achieved['C'])
            if intervene:
                self.selector = 'N'
            super().reselect()
            if intervene:
                self.audit[-1]['reason'] = 'one_ordinary_after_B'
            self.selector = saved
            if len(self.decisions) == 1:
                assert not intervene and self.audit[0]['reason'] != 'one_ordinary_after_B'

    five.Lane = Next
    five.m.worker = five.worker
    five.m.CHALLENGE_ARMS = LANES


def run_batch(five, pool, model, items):
    jobs = []
    for entry, old, path in items:
        p, actor, stream, _ = old['identity']
        for lane in LANES:
            arm = lane.removesuffix('_next')
            jobs.append(('full', actor, p, stream, 'acq', old['ordinal'], entry, lane,
                         old['before'][arm], old['previous_history'][arm]))
    assert len(jobs) == 32
    versions = [w._version for w in model.parameters()]
    data = iter(pool.batch(model, jobs))
    assert versions == [w._version for w in model.parameters()]
    for entry, old, path in items:
        row = {k: old[k] for k in ('identity','phase','ordinal','start_digest')}
        row.update(schema=SCHEMA, arms={}, before={}, after={}, previous_history={}, history={})
        for lane in LANES:
            result = next(data)
            assert result['arm'] == lane
            for key in ('before','previous_history'):
                row[key][lane] = old[key][lane.removesuffix('_next')]
            for key, name in (('arms','outcome'),('after','graph'),('history','history')):
                row[key][lane] = result[name]
        row = json.loads(json.dumps(row,allow_nan=False))
        check_replay(row, old, ARMS)
        five.m.save(path, row)
    assert next(data, None) is None


def run(args):
    os.environ['MEND_EXPERIMENT_ROOT'] = str(args.runtime.resolve(strict=True))
    sys.path.insert(0, str(args.five.resolve(strict=True)))
    import five
    if args.actor in BC:
        sys.path.insert(0, str(args.bc_code.resolve(strict=True)))
        from evaluate_bc import load_actor
        five.d.load_actor = lambda actor: load_actor(args.bc_models, actor)
    assert (five.WIDTH, five.m.WINDOW, five.m.HORIZON) == (32, 1000, 10000)
    five.setup()
    install(five)
    root = args.out.resolve() / 'formal' / 'next' / str(args.actor)
    root.mkdir(parents=True,exist_ok=True)
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(five.Pool(args.workers)) as pool, ZipFile(args.records) as z:
            source = Reference(z, args.actor)
            model, info = five.d.load_actor(args.actor)
            assert all(info[k] == source.metadata[k] for k in ('actor','role','sha256'))
            receipt = dict(schema=SCHEMA, actor=args.actor, width=32, workers=args.workers,
                torch=five.torch.__version__, device=five.torch.cuda.get_device_name(),
                model={k: info[k] for k in ('actor','role','sha256')},
                runner=five.m.sha(Path(__file__).resolve()),
                engines={name: five.m.sha(args.five/name)
                         for name in ('five.py','fixed.py','selectors_r2.py')})
            file = root/'protocol.json'
            if file.exists():
                assert five.m.read(file) == receipt
            else:
                five.m.save(file,receipt)
            for s in STREAMS:
                for first in range(1,41,8):
                    items = []
                    for i in range(first,first+8):
                        entry, old = source.fetch('P2',s,'acq',i)
                        path = root/f'P2_{s}'/f"acq_{entry['world']}.json"
                        items.append((entry,old,path))
                    if all(path.exists() for _,_,path in items):
                        for _,old,path in items:
                            check_replay(five.m.read(path), old, ARMS)
                        continue
                    run_batch(five,pool,model,items)
                    print(args.actor,s,first+7,flush=True)
            five.m.save(root/'complete.json',dict(actor=args.actor,worlds=80,lanes=320))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('runtime', 'five', 'records', 'out', 'bc-code', 'bc-models'):
        parser.add_argument('--' + name, type=Path, required=not name.startswith('bc-'))
    parser.add_argument('--actor', type=int, required=True, choices=PPO+BC)
    parser.add_argument('--workers', type=int, choices=range(0,17), default=4)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Do not use optimized mode.')
    if args.actor in BC and (not args.bc_models or not args.bc_code):
        parser.error('BC: use --bc-models and --bc-code.')
    run(args)


if __name__ == '__main__':
    main()
