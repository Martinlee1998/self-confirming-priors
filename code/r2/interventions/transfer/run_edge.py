"""Switch a single learned ranking feature at request two."""
import argparse, os, json, sys, gzip, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'channels'))
from channels22 import FP, FITS as DONORS, rank_candidates, sha, save

MODES=('R','W','O','E','A')
FIRST=43011000

def add_rankings(active):
    for stream in range(4):
        learned,reset=(active[stream,m] for m in ('E','R'))
        parents=learned['collect_wood']-reset['collect_wood']
        gate={'place_plant'} & parents
        only={k:set(v) for k,v in reset.items()}
        others={k:set(v) for k,v in learned.items()}
        only['collect_wood'].update(gate)
        others['collect_wood'].difference_update(gate)
        active[stream,'W']=only
        active[stream,'O']=others

def execute(a):
    ae=a.ae.resolve(strict=True)
    compute=ae/'dependencies/round2/compute'
    os.environ['NATIVE22_R2']=str(compute)
    os.environ['NATIVE22_COHORT']=str(ae/'type_increment')
    sys.path[:0]=[str(ae/d) for d in ('type_increment','api_validation','numerical_runtime')]+[str(a.kernel)]
    from engine import e, torch
    from fixed_actor import FixedWidthActor, bind_pool
    from prefetch_pool import CachedPool
    from audit_selector22 import verify_row
    from one_step import blockers, one_step, inverse
    assert Path(e.__file__).resolve()==compute/'eval_selector22.py'
    assert (e.HORIZON,e.WINDOW,e.DECISIONS)==(1024,192,24)
    # Resolve graph pairs before worker processes inherit the evaluation code.
    configs={d:json.loads((a.inputs/f'{d}.json').read_bytes()) for d in DONORS}
    registry={d:{(s,x):blockers(cfg['graphs'][str(s)][x],e.TARGETS)
                 for s in range(4) for x in 'ER'} for d,cfg in configs.items()}
    for active in registry.values():
        add_rankings(active)
    class Deploy(e.Episode):
        def __init__(self,spec,metadata):
            self.donor=metadata['donor']
            super().__init__(spec,{})
        def select(self):
            super().select()
            assert not self.mutable and not self.stop and not self.forced and self.mode=='N'
            d=self.decisions[-1]
            y='E' if self.arm=='A' else (self.arm if len(self.decisions)==2 else 'R')
            active=registry[self.donor]
            lock=active[self.stream,'E']
            support=d['ordinary_support']
            winners,scores,fallback=rank_candidates(lock,active[self.stream,y],self.mask,support)
            if y=='E':
                assert (winners,scores,fallback)==one_step(lock,self.mask,support)
            self.target=inverse(winners,d['target_uniform'])
            d.update(ranking_graph=y,target=self.target,eligible_max=winners,new_unlocks=scores,fallback=fallback)
    e.Episode=Deploy
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pool=bind_pool(CachedPool(a.workers,96,max_reset_states=64))
    try:
        torch.cuda.set_per_process_memory_fraction(.14)
        d=torch.load(a.checkpoint,weights_only=True,map_location='cpu')
        assert (d['seed'],d['completed_updates'],tuple(d['target_order']))==(a.fit,a.stage,e.TARGETS)
        model=e.make_model().eval()
        model.load_state_dict(d['model'],strict=True)
        actor=FixedWidthActor(model.requires_grad_(False).cuda(),32)
        marks=dict(stage=a.stage,fit=a.fit,checkpoint=sha(a.checkpoint),banks={'confirmation':FIRST},
                   edge_code=sha(Path(__file__)),arms=list(MODES),width=32,smoke=a.smoke,
                   torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                   matmul=torch.get_float32_matmul_precision(),cudnn=torch.backends.cudnn.version())
        receipt=json.loads((a.checkpoint.parent/f'stage_{a.stage}.json').read_bytes())
        assert (receipt['seed'],receipt['corpus'],receipt['updates'],receipt['sha256'])==(a.fit,'enriched',a.stage,marks['checkpoint'])
        maps=range(FIRST,FIRST+(2 if a.smoke else 64))
        fingerprints={}
        t0=time.monotonic()
        for donor in DONORS:
            cfg=a.inputs/f'{donor}.json'
            data=json.loads(cfg.read_bytes())
            assert data['fit']==donor and data['targets']==list(e.TARGETS)
            graphs=data['graphs']
            assert configs[donor]==data
            dest=a.out/str(a.stage)/str(a.fit)/str(donor)
            dest.mkdir(exist_ok=True,parents=True)
            save(dest/'contract.json',dict(**marks,donor=donor,graph_input=sha(cfg)))
            n=steps=0
            for i in range(0,len(maps),6):
                jobs=[((seed,s,arm,k+1,graphs[str(s)]['E'],{},'evaluation'),{'donor':donor})
                      for k,seed in enumerate(maps[i:i+6],i) for s in range(4) for arm in MODES]
                path=dest/f'confirmation_{i:02d}.jsonl.gz'
                if path.exists():
                    with gzip.open(path,'rt') as f:rows=[json.loads(line) for line in f]
                else:
                    rows=[]
                    for start in range(0,len(jobs),72):
                        rows.extend(pool.run(actor,jobs[start:start+72],coalesce_seconds=.002)[0])
                for (spec,_),r in zip(jobs,rows,strict=True):
                    assert tuple(r[k] for k in ('seed','stream','arm','ordinal'))==spec[:4]
                    assert r['graph_start']==r['graph_end']==spec[4]
                    verify_row(r)
                    fp=tuple(r[k] for k in FP)
                    assert fingerprints.setdefault(spec[:2],fp)==fp
                    assert not r['paired_commits'] and not r['ES_pair_credits']
                    steps+=len(r['actions'])
                    n+=1
                if not path.exists():
                    tmp=path.with_suffix('.part')
                    with gzip.open(tmp,'wt',encoding='utf8',compresslevel=2) as f:
                        for r in rows:f.write(json.dumps(r,separators=(',',':'))+'\n')
                    tmp.replace(path)
                print(a.fit,a.stage,donor,path.name,n,steps,round(time.monotonic()-t0,1),flush=True)
            assert n==len(maps)*4*len(MODES)
            save(dest/'complete.json',dict(stage=a.stage,fit=a.fit,donor=donor,confirmation=n,steps=steps))
        save(a.out/str(a.stage)/str(a.fit)/'complete.json',dict(donors=list(DONORS),fit=a.fit,stage=a.stage,episodes=len(DONORS)*n))
    finally:pool.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('ae','kernel','inputs','checkpoint','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--fit',type=int,required=True,choices=range(42110005,42110013))
    p.add_argument('--stage',type=int,required=True,choices=(20000,))
    p.add_argument('--workers',default=5,type=int,choices=range(1,13))
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if not __debug__:p.error('Run without -O')
    for k in ('OMP','MKL','OPENBLAS','NUMBA','NUMEXPR'):
        os.environ[k+'_NUM_THREADS']='1'
    execute(args)
