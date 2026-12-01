"""New real first-example curricula, parent-free bounded BC panel."""
import os,sys,time,json,pickle,hashlib,threading
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[2]
# Existing Python3.10 dependency environment; no installs. Import installed
# Crafter before repo (which also contains an unrelated vendored version).
sys.path.append('${PYTHON_SITE_PACKAGES}')
import crafter
sys.path[:0]=[str(REPO),str(REPO/'experiments/alpagd_rl/formal_20260810/pc3_v10_real_integration')]
import numpy as np
import torch
import torch.nn.functional as F
import ruamel.yaml as yaml
yaml.safe_load=lambda text:yaml.YAML(typ='safe',pure=True).load(text)
import teacher_catalog as tc
from four_controller_bc_pilot import _tensorize_teacher_catalog_attempt,_new_model_optimizer
from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import plan_prefix,replay_prefix
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.live_adapter import LiveObservableAdapter
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.explore_teacher import ObservationConsistentTeacher
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.sequence import ChunkSpan
from bounded_sequence import boundaries,forward_bounded,equivalence_check
torch.set_num_threads(1);torch.set_num_interop_threads(1)
assert torch.cuda.is_available()
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
def write(path,row):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(row,indent=2));tmp.replace(path)
write(ROOT/'runtime.json',{'torch':torch.__version__,'cuda':torch.cuda.get_device_name(),'crafter':crafter.__file__,'cgroup':Path('/proc/self/cgroup').read_text(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
smoke_model,smoke_opt=_new_model_optimizer(controller_seed=29999999,device=torch.device('cuda'))
smoke_loss=sum(p.square().mean() for p in smoke_model.parameters());smoke_loss.backward();smoke_opt.step()
write(ROOT/'cuda_smoke.json',{'cuda_adam_finite':bool(torch.isfinite(smoke_loss)),'seed':29999999,'off_budget':True,'reused_in_training':False,'peak_bytes':torch.cuda.max_memory_allocated()})
del smoke_model,smoke_opt,smoke_loss;torch.cuda.empty_cache()
names=dict(tc.TARGET_ITEMS)
for world in range(29000000,29000008):
 for order in ('ABCDE','BACDE'):
  path=ROOT/'trajectories'/f'{order}_{world}.pkl'
  if path.exists():continue
  prefix=plan_prefix(world);ordinal=0;h=replay_prefix(world,prefix,ordinal=ordinal)
  adapter=LiveObservableAdapter();teacher=ObservationConsistentTeacher();prev=-1;rows=[];events=[]
  try:
   for step in range(10000):
    code=order[step//2000];obs=adapter.capture(h,prev_action=prev)
    decision=teacher.decide(obs,names[code]);before=dict(h.achievements)
    row=tc._public_row(obs,decision,target_code=code,target=names[code],target_age_actions=step%2000,episode_boundary=prev==-1,world_seed=world,stream=ordinal,base_prefix_id=f'first-demo:{world}:{ordinal}')
    h.step(int(decision.action));prev=int(decision.action);row['terminal_after']=bool(h.terminal);rows.append(row)
    hits=[x for x in 'ABCDE' if h.achievements.get(names[x],0)>before.get(names[x],0)]
    if hits or h.terminal:events.append({'step':step+1,'requested':code,'hits':hits,'terminal':bool(h.terminal)})
    if h.terminal and step<9999:
     h.close();ordinal+=1;h=replay_prefix(world,prefix,ordinal=ordinal);adapter=LiveObservableAdapter();teacher=ObservationConsistentTeacher();prev=-1
  finally:h.close()
  path.parent.mkdir(exist_ok=True)
  temp=path.with_suffix('.tmp')
  with temp.open('wb') as f:pickle.dump({'attempt_kind':'first_demo_actual_curriculum','trajectory':rows,'world':world,'order':order,'events':events},f)
  temp.replace(path)
  write(ROOT/'audit'/f'{order}_{world}.json',{'world':world,'order':order,'actions':len(rows),'per_target_actions':2000,'events':events,'resets':ordinal,'trajectory_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
  print('COLLECT',order,world,len(rows),flush=True)
write(ROOT/'collection_complete.json',{'worlds':8,'courses':2,'actual_actions_each':80000})
for seed in (29001101,29001102):
 for order in ('ABCDE','BACDE'):
  out=ROOT/'models'/f'{seed}_{order}';out.mkdir(parents=True,exist_ok=True)
  if (out/'complete.json').exists():continue
  model,opt=_new_model_optimizer(controller_seed=seed,device=torch.device('cuda'))
  initial=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
  done=0;start_time=time.monotonic()
  if (out/'checkpoint.pt').exists():
   state=torch.load(out/'checkpoint.pt',map_location='cuda',weights_only=False);model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);done=state['updates']
  for index,world in enumerate(range(29000000,29000008)):
   if done>=(index+1)*250:continue
   with (ROOT/'trajectories'/f'{order}_{world}.pkl').open('rb') as f:attempt=pickle.load(f)
   episode=_tensorize_teacher_catalog_attempt(attempt,index);del attempt
   inputs=episode['inputs'];resets=boundaries(inputs);rng=np.random.default_rng(np.random.SeedSequence([seed,index]))
   if seed==29001101 and order=='ABCDE' and index==0:
    write(ROOT/'sequence_kat.json',equivalence_check(model,inputs,torch.device('cuda')))
   for local in range(250):
    opt.zero_grad(set_to_none=True)
    for lane in range(2):
     begin=int(rng.integers(0,10000-128+1));span=ChunkSpan(0,max(0,begin-64),begin,begin+128)
     result=forward_bounded(model,inputs,span,resets,torch.device('cuda'))
     labels=inputs['labels'][begin:begin+128].to('cuda')
     loss=F.cross_entropy(result['policy_logits'].reshape(-1,17),labels.reshape(-1))/2
     if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
     loss.backward()
     del result
    torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();done+=1
    if done==1 or done%50==0:
     write(out/'live_progress.json',{'updates':done,'elapsed_seconds':time.monotonic()-start_time,'peak_vram_bytes':torch.cuda.max_memory_allocated()})
   state={'model':model.state_dict(),'optimizer':opt.state_dict(),'updates':done,'seed':seed,'curriculum':order,'initial_sha256':initial,'parent':None}
   temp=out/'checkpoint.tmp';torch.save(state,temp);temp.replace(out/'checkpoint.pt')
   write(out/'progress.json',{'updates':done,'loss':float(loss)*2,'elapsed_seconds':time.monotonic()-start_time,'peak_vram_bytes':torch.cuda.max_memory_allocated(),'initial_sha256':initial})
   print('TRAIN',seed,order,done,flush=True);del episode,inputs;torch.cuda.empty_cache()
  write(out/'complete.json',{'updates':done,'label_positions':done*2*128,'initial_sha256':initial,'parent':None})
  del model,opt;torch.cuda.empty_cache()
write(ROOT/'training_complete.json',{'cells':4,'kind':'BC-only bounded first-example curriculum panel; competence/evaluation pending'})
