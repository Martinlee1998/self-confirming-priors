"""Independent full-corpus actors for the frozen-graph transfer experiment."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
for name in ('MKL', 'OPENBLAS', 'OMP', 'NUMBA', 'NUMEXPR'):
    os.environ[name+'_NUM_THREADS']='1'
import numpy as np
import torch
SEEDS=tuple(range(42110005,42110013))
STAGES=(4000,20000)
def write_json(path,data):
    with path.open('x',encoding='utf8') as out:
        json.dump(data,out,allow_nan=False,indent=2)

def load_bank(root,scheduled,prefix=None):
    files=sorted(root.glob('[0-9]*.npz')); reports=sorted(root.glob('[0-9]*.json'))
    rows=[json.loads(p.read_text())for p in reports];assert len(rows)==scheduled
    if prefix is not None:rows=rows[:prefix]
    sizes={r['seed']:r['steps']for r in rows};files=[f for f in files if int(f.stem) in sizes];assert len(files)==sum(r['steps']>0 for r in rows)
    lengths=np.asarray([sizes[int(p.stem)]for p in files]);offsets=np.cumsum(np.concatenate([[0],lengths[:-1]]));total=int(lengths.sum()); bank={}
    for i,p in enumerate(files):
        with np.load(p) as batch:
            for k in batch.files:
                v=batch[k];assert v.shape[0]==lengths[i]
                if k not in bank:bank[k]=np.empty((total,*v.shape[1:]),dtype=v.dtype)
                bank[k][offsets[i]:offsets[i]+lengths[i]]=v
    return bank,offsets,lengths

def run(seed,root,output):
    assert seed in SEEDS
    kind='enriched'
    out=output/f'enriched_{seed}';out.mkdir(exist_ok=False);t0=time.monotonic()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.32)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed)
    bank,starts,lens=load_bank(root,5888)
    assert len(lens)==5882 and int(lens.sum())==208582
    model=make_model().cuda();optimizer=torch.optim.Adam(model.parameters(),lr=2.5e-4)
    stages=STAGES;write_json(out/'start.json',{'seed':seed,'corpus':kind,'nonempty_maps':len(lens),'native_actions':int(lens.sum()),'fresh_init':True,'stages':stages,'real_positions_per_update':256,'lr':2.5e-4,'sampler':'positive-length map uniform; 8 chunks x 32 real positions with cyclic boundaries','training_label_is_teacher_native_action':True,'teacher_state_visible_to_policy':False})
    write_json(out/'runtime.json',dict(torch=str(torch.__version__),numpy=np.__version__,gpu=torch.cuda.get_device_name(),cudnn=torch.backends.cudnn.version(),precision=torch.get_float32_matmul_precision()))
    target_totals=torch.zeros(len(TARGETS),dtype=torch.int64,device='cuda');t1=time.monotonic()
    with (out/'progress.jsonl').open('x')as f:
        for update in range(1,stages[-1]+1):
            ep=rng.integers(len(lens),size=8);begin=np.asarray([rng.integers(lens[j])for j in ep]);ix=starts[ep][None,:]+(np.arange(32)[:,None]+begin[None,:])%lens[ep][None,:]
            b={k:torch.from_numpy(v[ix]).to('cuda') for k,v in bank.items()};b['episode_boundary'][0]=True
            target_totals+=b['target_onehot22'].sum((0,1)).long()
            optimizer.zero_grad(set_to_none=True);logits=policy_forward(model,b)['policy_logits'];loss=torch.nn.functional.cross_entropy(logits.reshape(-1,17),b['labels'].reshape(-1))
            if not torch.isfinite(loss):raise RuntimeError('Non-finite supervised loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
            if update%100==0 or update in stages:
                torch.cuda.synchronize();row={'update':update,'loss':float(loss),'sampled_positions':update*256};f.write(json.dumps(row)+'\n');f.flush();print(json.dumps(row),flush=True)
            if update in stages:
                path=out/f'checkpoint_{update}.pt';state={k:v.detach().cpu()for k,v in model.state_dict().items()};torch.save({'model':state,'seed':seed,'corpus':kind,'completed_updates':update,'target_order':TARGETS},path)
                write_json(out/f'stage_{update}.json',{'seed':seed,'corpus':kind,'updates':update,'positions':update*256,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'realized_target_positions':dict(zip(TARGETS,target_totals.cpu().tolist()))})
    write_json(out/'complete.json',{'stages':stages,'seed':seed})


if __name__=='__main__':
    if not __debug__: raise SystemExit('Assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compute',type=Path,required=True)
    p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.compute.resolve(strict=True)))
    from neural22 import TARGETS,make_model,policy_forward
    args.out.mkdir(exist_ok=True,parents=True)
    run(args.seed,args.corpus,args.out)
