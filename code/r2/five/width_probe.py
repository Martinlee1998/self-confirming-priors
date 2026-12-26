"""Same-device, same-precision width-one control for the ordinary N rule."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import time

import fixed
import five
from fixed import m, d, torch
from selectors_r2 import initial


def run(args, pool):
    spec=five.profile(args)
    archive=m.read(args.reference/'protocol.json')
    assert archive==dict(spec,smoke=False), (archive,spec)
    spec['scripts']['width_probe.py']=m.sha(__file__)
    spec.update(width=1,reference_width=32,arms=['N'],keys='original',evaluation=args.evaluation)
    path=args.root/'protocol.json'
    if path.exists():
        assert m.read(path)==spec
    else:
        m.save(path,spec)
    bank=m.read(args.reference/'bank.json')
    model,identity=d.load_actor(args.actor)
    versions=tuple(p._version for p in model.parameters())
    assert identity==m.read(args.reference/'model.json')
    m.save(args.root/'model.json',identity)
    keys=[(p,s) for p in ('P1','P2') for s in (0,1)]
    current={k:initial(five.base_for(k[0]).v11,k[0],'N') for k in keys}
    for phase,n in [('acq',40),('eval',args.evaluation)]:
        count=1 if args.smoke else n
        if phase=='eval':
            for (p,s),g in current.items():
                path=args.root/f'{p}_{s}'/'freeze.json'
                if path.exists():
                    assert m.read(path)==g
                else:
                    m.save(path,g)
        for i in range(count):
            t=time.monotonic()
            jobs,rows=[],[]
            for (p,s),graph in current.items():
                entry=bank[f'{p}_{s}'][phase][i]
                path=args.root/f'{p}_{s}'/f'{phase}_{entry["world"]}.json'
                ident=[p,args.actor,s,entry['world']]
                if path.exists():
                    saved=m.read(path)
                    assert saved['identity']==ident and saved['before']==graph
                    assert saved['ordinal']==i+1 and saved['start_digest']==entry['digest']
                    if phase=='acq':
                        current[p,s]=saved['after']
                    continue
                rows.append((path,ident,graph,entry))
                jobs.append((args.suite,args.actor,p,s,phase,i+1,entry,'N',graph,{}))
            if not jobs:
                continue
            result=pool.batch(model,jobs)
            assert versions==tuple(p._version for p in model.parameters())
            actions=0
            for (path,ident,before,entry),r in zip(rows,result,strict=True):
                p,_,s,_=ident
                assert r['arm']=='N' and not r['history'] and not r['outcome']['challenges']
                if phase=='eval':
                    assert r['graph']==before and not r['outcome']['updates']
                row=dict(identity=ident,ordinal=i+1,phase=phase,start_digest=entry['digest'],
                         before=before,after=r['graph'],N=r['outcome'])
                m.save(path,row)
                current[p,s]=r['graph']
                actions+=r['outcome']['step_count']
            wall=time.monotonic()-t
            print(json.dumps(dict(phase=phase,offset=i,actions=actions,wall=wall,aps=actions/wall)),flush=True)
    m.save(args.root/'complete.json',dict(suite=args.suite,actor=args.actor,smoke=args.smoke,
        width=1,acquisition=1 if args.smoke else 40,evaluation=1 if args.smoke else args.evaluation))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actor',type=int,required=True,choices=m.CONTROLLERS)
    p.add_argument('--suite',required=True,choices=('study2','study4'))
    p.add_argument('--workers',type=int,default=4,choices=range(5))
    p.add_argument('--reference-root',type=Path,default=Path('results/formal'))
    p.add_argument('--evaluation',type=int,default=100,choices=[20,100])
    p.add_argument('--out',type=Path,default=Path('width1'))
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if not __debug__:
        p.error('Run with validation enabled')
    args.root=args.out.resolve()/('smoke' if args.smoke else 'formal')/args.suite/str(args.actor)
    args.reference=args.reference_root.resolve()/args.suite/str(args.actor)
    args.root.mkdir(exist_ok=True,parents=True)
    with (args.root/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fixed.setup()
        # One row for each actor and softmax call; all other code paths stay identical.
        fixed.WIDTH=1
        m.worker=five.worker
        m.CHALLENGE_ARMS=()
        pool=five.Pool(args.workers)
        try:
            run(args,pool)
        finally:
            pool.close()


if __name__=='__main__':
    main()
