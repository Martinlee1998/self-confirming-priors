"""Switch the ranking at the second request under frozen ES eligibility."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

FITS=tuple(range(42110001,42110005))
SCHEDULES={'constant_R':('R','R'), 'second_E':('E','R'),
           'second_R':('R','E'), 'constant_E':('E','E')}
BANKS={'replay':42711000, 'confirmation':42911000}
ARMS={'replay':['constant_R','constant_E'], 'confirmation':list(SCHEDULES)}
FP=('reset_state_sha256','reset_rgb_sha256','primitive_uniform_sha256','decision_uniform_sha256')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p,value):
    if p.exists():
        assert json.loads(p.read_bytes())==value
        return
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n',encoding='utf8')
    tmp.replace(p)


def rank_at(arm, request):
    assert request >= 1
    second,other=SCHEDULES[arm]
    return second if request==2 else other


def rank_candidates(eligibility, ranking, mask, ordinary):
    """Rank roots of the eligibility graph by unlocks in the ranking graph."""
    left={t for t in eligibility if not mask[t]}
    roots={t for t in left if not (eligibility[t] & left)}
    assert ordinary and set(ordinary) <= left
    if not roots:
        return ordinary, {}, True
    assert roots==set(ordinary)
    counts=Counter()
    for target in left:
        missing=ranking[target] & left
        if len(missing)==1:
            counts[next(iter(missing))]+=1
    scores={t:counts[t] for t in ordinary}
    best=max(scores.values())
    return [t for t in ordinary if scores[t]==best], scores, False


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
    data=json.loads(a.inputs.read_bytes())
    assert Path(e.__file__).resolve()==compute/'eval_selector22.py'
    assert (e.HORIZON,e.WINDOW,e.DECISIONS)==(1024,192,24)
    assert list(e.TARGETS)==data['targets'] and sha(a.checkpoint)==data['checkpoint']
    assert data['fit'] in FITS
    graphs=data['graphs']
    active={(s,t):blockers(graphs[str(s)][t],e.TARGETS) for s in range(4) for t in 'ER'}

    class SecondRequest(e.Episode):
        def select(self):
            super().select()
            assert not self.mutable and not self.stop and not self.forced and self.mode=='N'
            y=rank_at(self.arm,len(self.decisions))
            d=self.decisions[-1]
            lock=active[self.stream,'E']
            rank=active[self.stream,y]
            support=d['ordinary_support']
            winners,scores,fallback=rank_candidates(lock,rank,self.mask,support)
            if y=='E':
                assert (winners,scores,fallback)==one_step(lock,self.mask,support)
            self.target=inverse(winners,d['target_uniform'])
            d.update(ranking_graph=y,target=self.target,eligible_max=winners,new_unlocks=scores,fallback=fallback)

    e.Episode=SecondRequest
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    a.out.mkdir(parents=True,exist_ok=True)
    pool=bind_pool(CachedPool(a.workers,96,max_reset_states=64))
    try:
        info=dict(fit=data['fit'],request2_code=sha(Path(__file__)),banks=BANKS,arms=ARMS,input_sha256=sha(a.inputs),
                  checkpoint=data['checkpoint'],kernel=sha(a.kernel/'one_step.py'),width=32,
                  gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),smoke=a.smoke,
                  matmul=torch.get_float32_matmul_precision(),cudnn=torch.backends.cudnn.version())
        save(a.out/'contract.json',info)
        torch.cuda.set_per_process_memory_fraction(.14)
        d=torch.load(a.checkpoint,weights_only=True,map_location='cpu')
        assert (d['seed'],d['completed_updates'],tuple(d['target_order']))==(data['fit'],20000,e.TARGETS)
        model=e.make_model().eval()
        model.load_state_dict(d['model'],strict=True)
        actor=FixedWidthActor(model.requires_grad_(False).cuda(),32)
        counts=Counter()
        t=time.monotonic()
        for bank in BANKS:
            maps=range(BANKS[bank],BANKS[bank]+(2 if a.smoke else 64))
            for i in range(0,len(maps),6):
                jobs=[((seed,s,arm,k+1,graphs[str(s)]['E'],{},'evaluation'),{})
                      for k,seed in enumerate(maps[i:i+6],i) for s in range(4) for arm in ARMS[bank]]
                file=a.out/f'{bank}_{i:02d}.jsonl.gz'
                if file.exists():
                    with gzip.open(file,'rt') as f: rows=[json.loads(line) for line in f]
                else:
                    rows=pool.run(actor,jobs,coalesce_seconds=.002)[0]
                fps={}
                for (spec,_),r in zip(jobs,rows,strict=True):
                    assert tuple(r[k] for k in ('seed','stream','arm','ordinal'))==spec[:4]
                    assert r['graph_start']==r['graph_end']==spec[4]
                    verify_row(r)
                    fp=tuple(r[k] for k in FP)
                    assert fps.setdefault(spec[:2],fp)==fp
                    assert not r['paired_commits'] and not r['ES_pair_credits']
                    counts[bank]+=1
                    counts['steps']+=len(r['actions'])
                if not file.exists():
                    tmp=file.with_suffix('.part')
                    with gzip.open(tmp,'wt',encoding='utf8',compresslevel=2) as f:
                        for r in rows:f.write(json.dumps(r,separators=(',',':'))+'\n')
                    tmp.replace(file)
                print(file.name,round(time.monotonic()-t,1),dict(counts),flush=True)
        assert all(counts[b]==(8 if a.smoke else 256)*len(ARMS[b]) for b in BANKS)
        save(a.out/'complete.json',dict(counts))
    finally:
        pool.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('ae','kernel','inputs','checkpoint','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--workers',default=5,type=int,choices=range(1,13))
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if not __debug__:p.error('Run without -O')
    for k in ('OMP','MKL','OPENBLAS','NUMBA','NUMEXPR'):
        os.environ[k+'_NUM_THREADS']='1'
    execute(args)
