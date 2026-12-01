"""A separately registered, bounded Adam-restart phase; original jobs untouched."""
import argparse,hashlib,json,time
import numpy as np
import torch
from teacher import HERE,TARGETS,write_json
from train import load_bank,make_model,policy_forward,SEEDS

def run(seed):
    assert seed in SEEDS;source=HERE/f'enriched_{seed}/checkpoint_20000.pt';old=torch.load(source,map_location='cpu',weights_only=False);assert old['corpus']=='enriched' and old['seed']==seed and old['completed_updates']==20000 and tuple(old['target_order'])==TARGETS
    digest=hashlib.sha256(source.read_bytes()).hexdigest();assert digest==json.loads((source.parent/'stage_20000.json').read_text())['sha256']
    out=HERE/f'continued_{seed}';out.mkdir(exist_ok=False);t0=time.monotonic();sample=seed+50000000;torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(sample);torch.cuda.manual_seed_all(sample);rng=np.random.default_rng(sample)
    bank,starts,lens=load_bank(HERE/'corpus',5888);model=make_model().cuda();model.load_state_dict(old['model']);optimizer=torch.optim.Adam(model.parameters(),lr=2.5e-4);assert len(optimizer.state)==0
    write_json(out/'start.json',{'seed':seed,'parent':source.name,'parent_sha256':digest,'initial_updates':20000,'additional_updates':20000,'total_endpoint_updates':40000,'adam_reset':True,'lr':2.5e-4,'grad_clip':1,'sampler_seed':sample,'positions_per_update':256,'nonempty_maps':len(lens),'available_demonstration_actions':int(lens.sum())});t=time.monotonic();counts=torch.zeros(22,dtype=torch.long,device='cuda')
    with (out/'progress.jsonl').open('x')as f:
        for it in range(1,20001):
            ids=rng.integers(len(lens),size=8);begin=np.array([rng.integers(lens[j])for j in ids]);ix=starts[ids][None,:]+(np.arange(32)[:,None]+begin[None,:])%lens[ids][None,:]
            b={k:torch.from_numpy(v[ix]).to('cuda')for k,v in bank.items()};b['episode_boundary'][0]=True;counts+=b['target_onehot22'].sum((0,1)).long()
            optimizer.zero_grad(set_to_none=True);scores=policy_forward(model,b)['policy_logits'];loss=torch.nn.functional.cross_entropy(scores.reshape(-1,17),b['labels'].reshape(-1));assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
            if it%100==0:
                torch.cuda.synchronize();row={'phase_update':it,'total_updates':20000+it,'loss':float(loss.detach()),'seconds':time.monotonic()-t};f.write(json.dumps(row)+'\n');f.flush();print(row,flush=True)
    weights=out/'checkpoint_40000.pt';torch.save({'model':{k:v.detach().cpu()for k,v in model.state_dict().items()},'seed':seed,'corpus':'enriched','completed_updates':40000,'phase_updates':20000,'target_order':TARGETS,'adam_restart':True,'parent_sha256':digest},weights)
    write_json(out/'stage_40000.json',{'seed':seed,'phase_updates':20000,'total_updates':40000,'parent_sha256':digest,'sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),'additional_sampled_positions':5120000,'additional_positions_by_goal':dict(zip(TARGETS,counts.cpu().tolist()))});write_json(out/'complete.json',{'seed':seed,'additional_updates':20000,'total_updates':40000,'seconds':time.monotonic()-t0})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);seed=p.parse_args().seed
    run(seed)
