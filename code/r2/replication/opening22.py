"""Switch the frozen graph after the first command, without changing the controller."""
import argparse
from collections import Counter
from copy import deepcopy
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ARMS=('EE','ER','RE','RR')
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
    graphs=data['graphs']
    active={(s,t):blockers(graphs[str(s)][t],e.TARGETS) for s in range(4) for t in 'ER'}

    class Switch(e.Episode):
        def select(self):
            opening=not self.decisions
            tag=self.arm[0 if opening else 1]
            later=self.provider
            if opening:
                # The later graph remains the immutable provider for the whole trajectory.
                g=deepcopy(graphs[str(self.stream)][tag])
                self.provider=e.TargetProvider(e.GraphState.from_json(g),mutable=False)
            super().select()
            self.provider=later
            assert not self.mutable and not self.stop and not self.forced and self.mode=='N'
            d=self.decisions[-1]
            winners,scores,fallback=one_step(active[self.stream,tag],self.mask,d['ordinary_support'])
            self.target=inverse(winners,d['target_uniform'])
            d.update(target=self.target,eligible_max=winners,new_unlocks=scores,fallback=fallback)

    e.Episode=Switch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    a.out.mkdir(parents=True,exist_ok=True)
    pool=bind_pool(CachedPool(a.workers,96,max_reset_states=64))
    try:
        info=dict(fit=data['fit'],opening_code=sha(Path(__file__)),input_sha256=sha(a.inputs),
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
        for bank in ('original','fresh'):
            maps=data[bank+'_maps'][:2 if a.smoke else 64]
            for i in range(0,len(maps),6):
                jobs=[((seed,s,arm,k+1,graphs[str(s)][arm[1]],{},'evaluation'),{})
                      for k,seed in enumerate(maps[i:i+6],i) for s in range(4) for arm in ARMS]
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
        assert counts['original']==counts['fresh']==(32 if a.smoke else 1024)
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
