"""Matched from-scratch BC curricula on retained original teacher trajectories."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / 'experiments/alpagd_rl/formal_20260810'
sys.path[:0] = [str(ROOT), str(BASE/'pc3_v10_real_integration')]
import torch
import torch.nn.functional as F
from four_controller_bc_pilot import _tensorize_teacher_catalog_attempt, _new_model_optimizer
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.sequence import ChunkSpan, forward_training_chunk

def write(path, value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--seeds',nargs='+',type=int,default=[2026111701,2026111702])
    p.add_argument('--output',type=Path,default=HERE)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.use_deterministic_algorithms(True)
    device=torch.device('cuda')
    path=HERE/'teacher-catalog-dev-r1.pkl'
    source=pickle.loads(path.read_bytes())
    episodes=[_tensorize_teacher_catalog_attempt(x,i) for i,x in enumerate(source['attempts'])]
    # Preserve original episode context. Only optimizer presentation order changes.
    chunks=[]
    for i,attempt in enumerate(source['attempts']):
        rows=attempt['trajectory']; start=0
        while start<len(rows):
            end=start+1
            while end<len(rows) and rows[end]['current_target']==rows[start]['current_target'] and end-start<32:
                end+=1
            chunks.append((rows[start]['current_target'],i,ChunkSpan(0,max(0,start-64),start,end)))
            start=end
    manifest={'date':'2026-11-17','source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'source_summary':source['summary'],'source_selection':source['selection'],
        'rows':sum(e['length'] for e in episodes),'chunks':len(chunks),
        'chunk_target_counts':dict(Counter(c[0] for c in chunks)),
        'initialization':'from scratch; no canonical warmstart','epochs':a.epochs,
        'seeds':a.seeds,'paired_curricula':['ABCDE','BACDE'],
        'change':'actual optimizer presentation order only; same examples/labels/contexts/budget',
        'deviation_from_published_bc':'32-action target-homogeneous loss chunks, one chunk per update; BC only, no DAgger/PPO',
        'source_attempt_count':len(episodes),'resource_limits':{'threads':4,'cuda_memory_fraction':.30}}
    write(a.output/'training_manifest.json',manifest)
    for seed in a.seeds:
        for order in ['ABCDE','BACDE']:
            output=a.output/f'seed_{seed}_{order}'
            output.mkdir(exist_ok=True)
            if (output/'complete.json').exists(): continue
            model,opt=_new_model_optimizer(controller_seed=seed,device=device)
            schedule=sorted(chunks,key=lambda c:(order.index(c[0]),c[1],c[2].loss_start))
            updates=0; started=time.monotonic(); history=[]
            initial_hash=hashlib.sha256(b''.join(x.detach().cpu().numpy().tobytes() for x in model.parameters())).hexdigest()
            for epoch in range(a.epochs):
                model.train(); losses=[]
                for target,index,span in schedule:
                    inputs={k:v.to(device) for k,v in episodes[index]['inputs'].items() if k!='labels'}
                    labels=episodes[index]['inputs']['labels'][span.loss_start:span.end].to(device)
                    opt.zero_grad(set_to_none=True)
                    result=forward_training_chunk(model,inputs,span)
                    loss=F.cross_entropy(result['policy_logits'].reshape(-1,17),labels.reshape(-1))
                    if not torch.isfinite(loss): raise ValueError('non-finite loss')
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                    opt.step(); updates+=1; losses.append(float(loss))
                history.append({'epoch':epoch+1,'mean_chunk_loss':sum(losses)/len(losses)})
                torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'seed':seed,'order':order,'epochs':epoch+1,'updates':updates,'initial_parameter_sha256':initial_hash},output/'checkpoint.pt')
                write(output/'progress.json',{'history':history,'elapsed_seconds':time.monotonic()-started,'updates':updates})
                print(seed,order,epoch+1,history[-1],flush=True)
            write(output/'complete.json',{'history':history,'updates':updates,'initial_parameter_sha256':initial_hash,'elapsed_seconds':time.monotonic()-started,'peak_gpu_memory':torch.cuda.max_memory_allocated()})
            del model,opt
            torch.cuda.empty_cache()

if __name__=='__main__': main()
