"""Fresh maps for challenge-budget comparisons (protocol: CONFIRM.md)."""
import argparse
from contextlib import closing
import fcntl
import json
import os
from pathlib import Path
import sys

from run_timing import PPO, BC, budget_choice
from train_confirm import CONFIRM

STREAMS = (851,852)
RULES = {'P2':('G',), 'CD':('G','Delay2'), 'DE':('Delay3',)}
ARMS = {p:tuple(n+suffix for n in names for suffix in ('','_one')) for p,names in RULES.items()}
SCHEMA = 'five-confirm-v1'


def admit(five):
    bank, exclusions, worlds = {}, {}, set()
    for s in STREAMS:
        key = f'P2_{s}'
        bank[key], exclusions[key] = {}, {}
        for phase, n in (('acq',40),('eval',100)):
            rec = five.m.qualify(('P2',s,phase,False))
            rows = rec['eligible']
            start = 33650001 + 1000*(s-851) + 200*(phase=='eval')
            tested = sorted(r['world'] for r in rows+rec['excluded'])
            assert tested == list(range(start,start+len(tested))) and len(rows)==n
            assert len(tested)<=n+16 and not worlds.intersection(tested)
            worlds.update(tested)
            bank[key][phase], exclusions[key][phase] = rows,rec['excluded']
    return bank,exclusions


def record(five, path, data):
    if path.exists():
        assert five.m.read(path)==data, f'Incompatible output: {path}'
    else:
        five.m.save(path,data)


def do_panel(args, five, bank, pool, model):
    keys = [(p,s) for p in RULES for s in STREAMS]
    graph = {(p,s): {a:five.initial(five.base_for(p).v11,p,a) for a in ARMS[p]} for p,s in keys}
    history = {(p,s): {a:{} for a in ARMS[p]} for p,s in keys}
    n = {phase:0 for phase in ('acq','eval')}
    versions = tuple(w._version for w in model.parameters())
    for phase,nmaps,block in (('acq',40,1),('eval',100,2)):
        for first in range(1,nmaps+1,block):
            wanted = []
            jobs = []
            for j in range(first,first+block):
                for p,s in keys:
                    rec = bank[f'P2_{s}'][phase][j-1]
                    path = args.root/f'{p}_{s}'/f"{phase}_{rec['world']}.json"
                    wanted.append((p,s,j,rec,path))
                    for a in ARMS[p]:
                        jobs.append(('full',args.actor,p,s,phase,j,rec,a,graph[p,s][a],history[p,s][a]))
            assert len(jobs)==16*block
            n[phase]+=len(jobs)
            data = None if all(k[-1].exists() for k in wanted) else iter(pool.batch(model,jobs))
            assert versions==tuple(w._version for w in model.parameters())
            for p,s,j,rec,path in wanted:
                saved = dict(schema=SCHEMA, mode='confirm',identity=[p,args.actor,s,rec['world']],
                             phase=phase,ordinal=j,start_digest=rec['digest'],
                             before=graph[p,s],previous_history=history[p,s])
                if data is None:
                    row = five.m.read(path)
                    assert all(row[k]==v for k,v in saved.items())
                else:
                    row = dict(saved, arms={}, after={}, history={})
                    for a in ARMS[p]:
                        out = next(data)
                        assert out['arm']==a
                        for k,f in [('arms','outcome'),('after','graph'),('history','history')]:
                            row[k][a] = out[f]
                    row = json.loads(json.dumps(row,allow_nan=False))
                    record(five,path,row)
                if phase=='acq':
                    graph[p,s], history[p,s] = row['after'],row['history']
                else:
                    assert row['before']==row['after'] and row['previous_history']==row['history']
                    assert not any(x['updates'] or x['challenges'] for x in row['arms'].values())
            if data is not None:
                assert next(data,None) is None
            print(args.actor,phase,first+block-1,n[phase],flush=True)
    return dict(actor=args.actor,worlds={'acq':40,'eval':100},
                acquisition_lanes=n['acq'],evaluation_lanes=n['eval'])


def run(args):
    os.environ['MEND_EXPERIMENT_ROOT'] = str(args.runtime.resolve(strict=True))
    sys.path.insert(0,str(args.five.resolve(strict=True)))
    import five
    if args.actor not in PPO:
        sys.path.insert(0,str(args.bc_code.resolve(strict=True)))
        from evaluate_bc import load_actor
        five.d.load_actor = lambda actor: load_actor(args.bc_models,actor)
    assert (five.WIDTH,five.m.WINDOW,five.m.HORIZON)==(32,1000,10000)
    five.setup()
    five.choose = budget_choice
    five.m.worker = five.worker
    five.m.CHALLENGE_ARMS = tuple(sorted(set(a for names in ARMS.values() for a in names)))
    root = args.out.resolve()/'formal'/'confirm'
    root.mkdir(parents=True,exist_ok=True)
    with (root/'bank.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not (root/'bank.json').exists():
            bank,exclusions = admit(five)
            record(five,root/'exclusions.json',exclusions)
            record(five,root/'bank.json',bank)
        bank = five.m.read(root/'bank.json')
    args.root = root/str(args.actor)
    args.root.mkdir(exist_ok=True)
    with (args.root/'controller.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        record(five,args.root/'bank.json',bank)
        with closing(five.Pool(args.workers)) as pool:
            model,info = five.d.load_actor(args.actor)
            assert info['actor']==args.actor
            proto = dict(schema=SCHEMA,mode='confirm',actor=args.actor,width=32,window=1000,
                         horizon=10000,workers=args.workers,torch=five.torch.__version__,
                         device=five.torch.cuda.get_device_name(),
                         model={k:info[k] for k in ('actor','role','sha256')},
                         runner=five.m.sha(Path(__file__).resolve()),
                         engines={k:five.m.sha(args.five/k) for k in ('five.py','fixed.py','selectors_r2.py')})
            record(five,args.root/'protocol.json',proto)
            receipt = do_panel(args,five,bank,pool,model)
            record(five,args.root/'complete.json',receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('runtime', 'five', 'out', 'bc-code', 'bc-models'):
        parser.add_argument('--' + name, type=Path, required=not name.startswith('bc-'))
    parser.add_argument('--actor', type=int, required=True, choices=PPO+BC+CONFIRM)
    parser.add_argument('--workers', type=int, choices=range(0,17), default=4)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Do not use optimized mode.')
    if args.actor not in PPO and (not args.bc_models or not args.bc_code):
        parser.error('BC: use --bc-models and --bc-code.')
    run(args)


if __name__ == '__main__':
    main()
