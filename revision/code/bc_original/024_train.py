"""Matched optimization of retained and enriched native22 demonstration corpora."""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
from teacher import HERE, R2, TARGETS, write_json
from neural22 import make_model,policy_forward

SEEDS=(42110001,42110002,42110003,42110004)
STAGES=(4000,12000,20000)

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

def run(kind,seed,smoke=False):
    if not smoke:assert (HERE/'FORMAL_GO.json').is_file() and seed in SEEDS and (kind=='enriched' or seed in SEEDS[:2])
    root=(HERE/'corpus_smoke_v2' if smoke else R2/'corpus' if kind=='archived' else HERE/'corpus')
    if kind!='archived' or smoke:assert (root/'complete.json').exists()
    run_id='smoke_fit' if smoke else f'{kind}_{seed}'
    out=HERE/run_id;out.mkdir(exist_ok=False);t0=time.monotonic()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed)
    bank,starts,lens=load_bank(root,32 if smoke else 512 if kind=='archived' else 5888,512 if kind=='enriched512' else None)
    model=make_model().cuda();optimizer=torch.optim.Adam(model.parameters(),lr=2.5e-4)
    stages=(8,) if smoke else STAGES;write_json(out/'start.json',{'seed':seed,'corpus':kind,'nonempty_maps':len(lens),'native_actions':int(lens.sum()),'fresh_init':True,'stages':stages,'real_positions_per_update':256,'lr':2.5e-4,'sampler':'positive-length map uniform; 8 chunks x 32 real positions with cyclic boundaries','training_label_is_teacher_native_action':True,'teacher_state_visible_to_policy':False})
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
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['archived','enriched','enriched512']);p.add_argument('seed',type=int);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    run(a.kind,a.seed,a.smoke)
