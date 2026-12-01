"""Disjoint teacher engineering and a fixed native demonstration corpus, without policy evaluation."""
import argparse, collections, concurrent.futures, json, os, sys, time
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
R2=Path(os.environ.get('NATIVE22_R2',str(HERE.parents[1]/'runtime'/'compute')))
sys.path.insert(0,str(R2))
from neural22 import PublicCapture, TARGETS
from eval_selector22 import StableEnv
from run_native_blind import Full22, NativeReadOnlyView

FOCUS=('collect_wood','place_table','make_wood_pickaxe','collect_stone','place_stone','make_wood_sword','make_iron_sword','eat_cow')
CYCLE=tuple(TARGETS)+FOCUS*3
assert len(CYCLE)==46 and len(set(CYCLE))==22

def write_json(p,v):
    with p.open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,allow_nan=False);f.write('\n')

def single(spec):
    seed,target,horizon,out=spec;out=Path(out);env=StableEnv(seed=seed);obs=env.reset();cap=PublicCapture();rows=[];hits={};t0=time.monotonic()
    def step(a):
        nonlocal obs
        a=int(a);row=cap.capture(env,obs,target,len(rows));row['labels']=np.int64(a);rows.append(row)
        ret=env.step(a);obs=ret[0];cap.prev=a
        for name,n in ret[3]['achievements'].items():
            if n and name not in hits:hits[name]=len(rows)
        return ret
    try:
        teacher=Full22(NativeReadOnlyView(env),step,horizon=horizon);response=teacher.execute(target)
        assert len(rows)<=horizon
        if rows:
            with (out/f'{seed:08d}.npz').open('xb') as f:np.savez_compressed(f,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
        report={'seed':seed,'target':target,'steps':len(rows),'response':response,'first_hits':hits,'focal_hit_at_192':hits.get(target,10**9)<=192,'target_hit':target in hits,'seconds':time.monotonic()-t0}
        write_json(out/f'{seed:08d}.json',report);return report
    finally:
        if hasattr(env,'close'):env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['smoke','formal']);p.add_argument('--workers',type=int,default=8);p.add_argument('--horizon',type=int,default=1024);p.add_argument('--attempt',type=int,default=1);args=p.parse_args()
    if args.mode=='formal':assert (HERE/'FORMAL_GO.json').exists(),'Formal generation requires review'
    assert args.mode=='smoke' or args.attempt==1
    out=HERE/(('corpus_smoke' if args.attempt==1 else f'corpus_smoke_v{args.attempt}') if args.mode=='smoke' else 'corpus');out.mkdir(exist_ok=False)
    schedule=([ (42008000+k,FOCUS[k%8]) for k in range(32)] if args.mode=='smoke' else [(42100000+k,CYCLE[k%46])for k in range(128*46)])
    write_json(out/'plan.json',dict(mode=args.mode,horizon=args.horizon,scheduled=schedule,workers=args.workers,stable_native=True))
    t=time.monotonic();rs=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(single,[(s,g,args.horizon,str(out))for s,g in schedule],chunksize=1):
            rs.append(r)
            if len(rs)%128==0:print('episodes',len(rs),'seconds',round(time.monotonic()-t),flush=True)
    summary={'episodes':len(rs),'positions':sum(r['steps']for r in rs),'seconds':time.monotonic()-t,'per_target':{g:{'maps':len(a),'steps':sum(v['steps']for v in a),'hit192':sum(v['focal_hit_at_192']for v in a),'hit':sum(v['target_hit']for v in a),'zero':sum(v['steps']==0 for v in a)}for g in TARGETS for a in [[r for r in rs if r['target']==g]] if a}}
    write_json(out/'complete.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
