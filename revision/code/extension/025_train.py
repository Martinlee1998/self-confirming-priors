"""Paired supervision labels on one immutable real cyclic corpus."""
import os,sys,time,json,hashlib,bisect,threading
from pathlib import Path
import numpy as np
from runtime import HERE,FIELDS,save,digest,deadline_check
import torch
import torch.nn.functional as F
from four_controller_bc_pilot import _new_model_optimizer
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.sequence import ChunkSpan,forward_training_chunk
SMOKE='--engineering' in sys.argv
def init_runtime():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def load_corpus(folder):
 receipt=json.loads((folder/'collection_complete.json').read_text())
 if digest(folder/'corpus.npz')!=receipt['corpus_file_sha256']:raise RuntimeError('Corpus checksum changed')
 with np.load(folder/'corpus.npz',allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
 for k in arrays:
  if hashlib.sha256(np.ascontiguousarray(arrays[k]).tobytes()).hexdigest()!=receipt['array_hashes'][k]:raise RuntimeError('Changed input/label array')
 t=len(arrays['strong_labels']);assert t>0 and len(arrays['shadow_labels'])==t
 inputs={k:torch.from_numpy(arrays[k]).unsqueeze(1) for k in FIELDS}
 resets=np.flatnonzero(arrays['episode_boundary']).tolist();assert resets[0]==0
 for lo,hi in zip(resets,resets[1:]+[t]):
  assert arrays['prev_action'][lo]==-1
  assert np.array_equal(arrays['prev_action'][lo+1:hi],arrays['strong_labels'][lo:hi-1])
 return arrays,inputs,resets,receipt
def view(inputs,indices,device):return {k:v[indices].to(device) for k,v in inputs.items()}
def forward_lane(model,inputs,resets,start,device,block=64):
 t=len(inputs['pixels']);begin=resets[bisect.bisect_right(resets,start)-1]
 hidden=model.initial_hidden(1,device=device)
 with torch.no_grad():
  for lo in range(begin,start,block):hidden=model(**view(inputs,slice(lo,min(lo+block,start)),device),hidden=hidden)['final_hidden'].detach()
 indices=(np.arange(128)+start)%t
 return model(**view(inputs,indices,device),hidden=hidden),indices
def kat(arrays,inputs,resets):
 model,_=_new_model_optimizer(controller_seed=29999997,device=torch.device('cpu'))
 # Last real episode -> corpus wrap exercises a TRUE first-row reset, no padding.
 start=len(arrays['strong_labels'])-1;begin=resets[bisect.bisect_right(resets,start)-1]
 prefix=np.arange(begin,start);loss=(np.arange(128)+start)%len(arrays['strong_labels'])
 ids=np.concatenate([prefix,loss]);reference=view(inputs,ids,torch.device('cpu'))
 span=ChunkSpan(0,max(0,len(prefix)-64),len(prefix),len(prefix)+128)
 ref=forward_training_chunk(model,reference,span)
 labels=torch.from_numpy(arrays['strong_labels'][loss]).long()
 params=tuple(model.parameters())
 rg=torch.autograd.grad(F.cross_entropy(ref['policy_logits'].reshape(-1,17),labels),params,allow_unused=True)
 got,idx=forward_lane(model,inputs,resets,start,torch.device('cpu'))
 gg=torch.autograd.grad(F.cross_entropy(got['policy_logits'].reshape(-1,17),labels),params,allow_unused=True)
 torch.testing.assert_close(got['policy_logits'],ref['policy_logits'],rtol=1e-4,atol=5e-6)
 errors=[]
 for a,b in zip(rg,gg):
  assert (a is None)==(b is None)
  if a is not None:
   torch.testing.assert_close(a,b,rtol=1e-4,atol=5e-6);errors.append(float((a-b).abs().max()))
 assert any(bool(arrays['episode_boundary'][i]) for i in idx)
 return {'passed':True,'actual_reset_in_loss_span':True,'max_logit_error':float((got['policy_logits']-ref['policy_logits']).abs().max()),'max_gradient_error':max(errors),'optimizer_updates':0,'GPU':False}
def run():
 init_runtime()
 deadline_check()
 folder=HERE/('engineering' if SMOKE else 'data')
 arrays,inputs,resets,receipt=load_corpus(folder)
 proof=kat(arrays,inputs,resets);save(folder/'sequence_kat.json',proof)
 device=torch.device('cpu' if SMOKE else 'cuda')
 if not SMOKE:
  assert torch.cuda.is_available()
 total=1 if SMOKE else 4000;t=len(arrays['strong_labels']);initials={};finals=[]
 seeds=(29999996,) if SMOKE else (29001101,29001102)
 for seed in seeds:
  plan=np.random.default_rng(np.random.SeedSequence([20261118,seed,31600000])).integers(0,t,size=(4000,2))
  plan_hash=hashlib.sha256(plan.tobytes()).hexdigest();np.save(folder/f'sampling_{seed}.npy',plan)
  save(folder/f'sampling_{seed}.json',{'seed':seed,'shape':list(plan.shape),'sample_plan_sha256':plan_hash,'rng':[20261118,seed,31600000],'corpus_rows':t,'strong_only':True,'locked_before_fit':True})
  for role in ('strong',):
   out=(folder/'models' if SMOKE else HERE/'models')/f'{seed}_{role}';out.mkdir(parents=True,exist_ok=True)
   if (out/'complete.json').exists():
    old=json.loads((out/'complete.json').read_text());assert old['updates']==total and old['sample_plan_sha256']==plan_hash
    initials[seed,role]=old['initial_sha256'];finals.append(old);continue
   model,opt=_new_model_optimizer(controller_seed=seed,device=device)
   initial=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest();initials[seed,role]=initial
   save(out/'initialization.json',{'seed':seed,'role':role,'initial_sha256':initial,'parent':None,'sample_plan_sha256':plan_hash,'public_inputs_sha256':receipt['public_inputs_sha256'],'before_optimizer_updates':True})
   if role=='shadow':assert initials[seed,'strong']==initial
   archived=HERE.parent/'teacher_label_panel/models'/f'{seed}_strong'/'complete.json'
   if not SMOKE:
    assert archived.exists() and json.loads(archived.read_text())['initial_sha256']==initial
   done=0
   if (out/'checkpoint.pt').exists():
    state=torch.load(out/'checkpoint.pt',map_location=device,weights_only=False)
    assert state['seed']==seed and state['role']==role and state['initial_sha256']==initial and state['sample_plan_sha256']==plan_hash
    model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);done=state['updates']
   started=time.monotonic();start_updates=done
   for update in range(done,total):
    deadline_check()
    opt.zero_grad(set_to_none=True);losses=[]
    for start in plan[update]:
     result,idx=forward_lane(model,inputs,resets,int(start),device)
     labels=torch.from_numpy(arrays[f'{role}_labels'][idx]).long().to(device)
     loss=F.cross_entropy(result['policy_logits'].reshape(-1,17),labels)/2
     if not torch.isfinite(loss):raise RuntimeError('Nonfinite paired loss')
     loss.backward();losses.append(float(loss))
    gradient=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1));opt.step();done=update+1
    if done%25==0 or done==total:
     save(out/'live_progress.json',{'updates':done,'loss':sum(losses),'elapsed_seconds':time.monotonic()-started,'gradient':gradient,'peak_vram_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else 0})
    if done%250==0 or done==total:
     temp=out/'checkpoint.tmp'
     torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'seed':seed,'role':role,'updates':done,'initial_sha256':initial,'parent':None,'sample_plan_sha256':plan_hash,'public_inputs_sha256':receipt['public_inputs_sha256']},temp);temp.replace(out/'checkpoint.pt')
   used=np.unique((plan[:total,:,None]+np.arange(128)).reshape(-1)%t)
   final={'seed':seed,'role':role,'updates':done,'parent':None,'initial_sha256':initial,'sample_plan_sha256':plan_hash,'public_inputs_sha256':receipt['public_inputs_sha256'],'label_positions':done*256,'unique_physical_rows_sampled':len(used),'unique_maps_sampled':np.unique(arrays['world_ids'][used]).tolist(),'elapsed_seconds_this_invocation':time.monotonic()-started,'updates_this_invocation':done-start_updates,'final_model_sha256':hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest(),'checkpoint_sha256':digest(out/'checkpoint.pt')}
   save(out/'complete.json',final);finals.append(final)
   del model,opt
   if device.type=='cuda':torch.cuda.empty_cache()
 if not SMOKE:
  assert initials[29001101,'strong']!=initials[29001102,'strong']
 save(folder/'training_smoke_complete.json' if SMOKE else HERE/'training_complete.json',{'cells':len(finals),'updates_each':total,'smoke':SMOKE,'models':finals,'all_two_final':not SMOKE})
if __name__=='__main__':
 try:run()
 except Exception as exc:
  import traceback
  save(HERE/('smoke_training_failure.json' if SMOKE else 'training_failure.json'),{'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()});raise
