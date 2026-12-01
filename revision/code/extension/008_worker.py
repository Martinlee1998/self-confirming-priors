"""One fixed CUDA model, one CPU thread; engineering emits no efficacy data."""
import os,sys,time,json,argparse,copy,inspect,hashlib
from pathlib import Path
from runtime import HERE,REPO,SEEDS,PRIORS,STREAMS,ACQ,EVAL,FIELDS,PROTOCOL_SHA,save,sha,fixtures
from selector import instrument
def main(mode,index):
 clock=json.loads((HERE/'engineering_clock.json').read_text());deadline=clock['deadline_unix']
 def check_time():
  if time.time()>=deadline:raise TimeoutError('Engineering-start+6h hard deadline')
 def barrier(tag):
  if mode!='engineering':return
  path=HERE/'engineering/barriers'/tag;path.mkdir(parents=True,exist_ok=True)
  save(path/f'{index}.json',{'time':time.time()})
  while not all((path/f'{n}.json').exists() for n in (0,1)):check_time();time.sleep(.02)
 check_time();assert sha(HERE/'PROTOCOL.md')==PROTOCOL_SHA
 assert set(os.sched_getaffinity(0))=={24+2*index}
 bases=fixtures()
 import numpy as np
 import torch
 from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model import TargetFreeRecurrentPolicy
 from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import plan_prefix,replay_prefix,assert_equal_handoff,HandoffError
 from experiments.alpagd_rl.formal_20260810.q0_state_bank.planner import PlannerError
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.cuda.set_per_process_memory_fraction(.28)
 device=torch.device('cuda');seed=SEEDS[index];load_start=time.monotonic()
 folder=HERE.parent/'teacher_coverage_extension/models'/f'{seed}_strong'
 state=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False);receipt=json.loads((folder/'complete.json').read_text())
 assert state['seed']==seed and state['role']=='strong' and state['updates']==receipt['updates']==4000 and state['parent'] is None
 assert state['initial_sha256']==receipt['initial_sha256'] and state['public_inputs_sha256']==receipt['public_inputs_sha256']
 model=TargetFreeRecurrentPolicy();model.load_state_dict(state['model'],strict=True);del state
 assert set(inspect.signature(model.forward).parameters)==set(FIELDS)|{'hidden'}
 model=model.eval().to(device)
 for parameter in model.parameters():parameter.requires_grad_(False)
 versions=tuple(p._version for p in model.parameters());torch.cuda.synchronize()
 model_identity={'seed':seed,'updates':4000,'checkpoint_sha256':receipt['checkpoint_sha256'],'initial_sha256':receipt['initial_sha256'],'public_inputs_sha256':receipt['public_inputs_sha256']}
 load_wall=time.monotonic()-load_start;engineering_rows=[];completed_episodes=0
 def allowed(e):
  return isinstance(e,PlannerError) and str(e) in {'terminal_or_horizon','no_reachable_goal'} or isinstance(e,HandoffError) and str(e) in {'PC-3 prefix continued after terminal','PC-3 replay did not reach a live stepped handoff'}
 for prior in PRIORS:
  base=bases[prior]
  for stream in STREAMS:
   block=HERE/mode/f'{seed}_{prior}_{stream}';block.mkdir(parents=True,exist_ok=True)
   graphs={a:base._initial_corrupt_graph() for a in ACQ};histories={a:{} for a in ACQ};frozen=None
   for phase,arms,count in [('acq',ACQ,1 if mode=='engineering' else 40),('eval',EVAL,1 if mode=='engineering' else 100)]:
    if phase=='eval':
     frozen={**{a:g.to_json() for a,g in graphs.items()},'O':base._initial_eval_graph('O').to_json(),'fixed_wrong':base._initial_eval_graph('F').to_json()}
     if mode=='formal':save(block/'freeze.json',{'graphs':frozen,'history':histories,'model':model_identity})
    barrier(f'{prior}_{stream}_{phase}')
    for ordinal in range(count):
     check_time();phase_start=time.monotonic()
     world=(31990000+(0 if prior=='P1' else 2)+stream if mode=='engineering' else (31800000 if phase=='acq' else 31900000)+(10000 if prior=='P2' else 0)+stream*1000+ordinal)
     path=block/f'{phase}_{world}.json';before={a:g.to_json() for a,g in graphs.items()}
     if mode=='formal' and path.exists():
      old=json.loads(path.read_text());assert old['world']==world and old['model']==model_identity and old['before']==before
      if not old['eligible']:
       assert old['after']==before and old['history']==histories
       assert (HERE/mode/'shared_exclusions'/f'{phase}_{world}.json').exists()
       if phase=='eval':assert old['frozen']==frozen
       continue
      if phase=='acq':graphs={a:base.v11.GraphState.from_json(g) for a,g in old['after'].items()};histories=old['history']
      else:assert old['after']==before and old['frozen']==frozen
      continue
     handoffs={};reset_wall={};prefix_start=time.monotonic();start_error=None;start_digest=None;prefix=None
     try:
      prefix=plan_prefix(world);prefix_wall=time.monotonic()-prefix_start
      for pos,arm in enumerate(arms):
       reset_start=time.monotonic();handoffs[arm]=replay_prefix(world,prefix,ordinal=pos);reset_wall[arm]=time.monotonic()-reset_start
      reference=next(iter(handoffs.values()))
      for arm,handoff in handoffs.items():
       eq_start=time.monotonic();assert_equal_handoff(reference,handoff);reset_wall[arm]+=time.monotonic()-eq_start
      rng_state=reference.environment_rng
      payload=json.dumps({'inventory':reference.inventory,'achievements':reference.achievements,'position':reference.player_position,'facing':reference.player_facing,'time':reference.environment_time,'health':reference.health,'rng':[rng_state[0],rng_state[1].tolist(),int(rng_state[2]),int(rng_state[3]),float(rng_state[4])]},sort_keys=True).encode()
      start_digest=hashlib.sha256(reference.observation().tobytes()+reference.semantic.tobytes()+payload).hexdigest()
     except (PlannerError,HandoffError) as exc:
      for handoff in handoffs.values():handoff.close()
      handoffs={}
      if not allowed(exc):raise
      start_error={'type':type(exc).__name__,'reason':str(exc),'before_policy':True}
     starts=HERE/mode/'shared_starts'/f'{phase}_{world}';starts.mkdir(parents=True,exist_ok=True)
     start_record={'eligible':start_error is None,'digest':start_digest,'error':start_error}
     if (starts/f'{index}.json').exists():assert json.loads((starts/f'{index}.json').read_text())==start_record,'resume start identity drift'
     else:save(starts/f'{index}.json',start_record)
     shared_wait=time.monotonic()
     while not all((starts/f'{j}.json').exists() for j in (0,1)):check_time();time.sleep(.02)
     peers=[json.loads((starts/f'{j}.json').read_text()) for j in (0,1)]
     if any(not peer['eligible'] for peer in peers):
      for handoff in handoffs.values():handoff.close()
      exclusion={'world':world,'phase':phase,'common_to_all_policies_and_arms':True,'policy_invoked':False,'start_reports':peers}
      save(HERE/mode/'shared_exclusions'/f'{phase}_{world}.json',exclusion)
      save(path,{'world':world,'model':model_identity,'eligible':False,'common_exclusion':exclusion,'before':before,'after':before,'history':histories,'frozen':frozen if phase=='eval' else None,'arms':{},'native_prefix_cost_unknown_on_failed_start':True})
      if mode=='engineering':engineering_rows.append({'prior':prior,'stream':stream,'phase':phase,'eligible':False,'no_timing_admission':True})
      continue
     assert peers[0]['digest']==peers[1]['digest'],'unequal cross-policy handoff: integrity failure, not exclusion'
     start_wait_wall=time.monotonic()-shared_wait
     rng=np.random.default_rng(np.random.SeedSequence([20261118,world,stream,318 if phase=='acq' else 319]));tu=rng.random(10001);au=rng.random(10001)
     uniform_folder=HERE/mode/'uniforms';uniform_folder.mkdir(parents=True,exist_ok=True)
     tmp=uniform_folder/f'{phase}_{world}.{os.getpid()}.npz';np.savez(tmp,target=tu,action=au);tmp.replace(uniform_folder/f'{phase}_{world}.npz')
     results={};timings=[]
     try:
      for arm in arms:
       check_time();torch.cuda.synchronize();policy_start=time.monotonic()
       graph=graphs[arm] if phase=='acq' else base.v11.GraphState.from_json(frozen[arm]);graph_before=graph.to_json()
       provider=base.v11.TargetProvider(graph,mutable=phase=='acq');enabled=phase=='acq' and arm!='N'
       original=base._select_target;calls=[]
       if enabled:
        original,selector,calls=instrument(base,'G' if arm=='G' else 'E');base._select_target=selector
       try:
        result=base._run_arm(model=model,handoff=handoffs[arm],provider=provider,device=device,target_uniforms=tu,action_uniforms=au,mode='ES' if enabled else 'O' if arm=='O' else 'F' if arm=='fixed_wrong' else 'N',world=world,es_history=histories[arm] if enabled else None,selection_mode=None if enabled else 'ordinary')
       finally:base._select_target=original
       torch.cuda.synchronize();policy_wall=time.monotonic()-policy_start
       actions=sum(result['target_action_counts'].values());assert 0<actions<=10000 and result['optimizer_steps']==0
       assert versions==tuple(p._version for p in model.parameters())
       assert not any(c.get('neutral_follow') for c in result['es_challenges'])
       if arm=='G' and phase=='acq':assert calls and calls[0]['ordinary_gate'] and calls[0]['chosen_pair'] is None and not any(c['ordinary_gate'] for c in calls[1:])
       if phase=='eval':assert graph.to_json()==graph_before and not result['es_challenges']
       else:
        for i,a in enumerate('ABCDE'):
         for j,b in enumerate('ABCDE'):
          h=result['first_hit_steps'];seen=i!=j and h[a] is not None and h[b] is not None;idx=i*5+j
          assert graph.alpha[idx]==graph_before['alpha'][idx]+int(seen and h[a]<h[b])
          assert graph.beta[idx]==graph_before['beta'][idx]+int(seen and h[b]<h[a])
       completed_episodes+=1
       timings.append({'arm':arm,'reset_replay_wall':reset_wall[arm],'policy_wall':policy_wall,'episode_wall':reset_wall[arm]+policy_wall,'reset_replay_actions':len(prefix),'post_handoff_policy_actions':actions,'frozen_weights':True,'native_action_budget_valid':True,'graph_invariants':True})
       if mode=='formal':results[arm]={**result,'decisions':calls}
     finally:
      for handoff in handoffs.values():handoff.close()
     phase_wall=time.monotonic()-phase_start
     timing={'prior':prior,'stream':stream,'phase':phase,'world':world,'eligible':True,'shared_prefix_wall':prefix_wall,'prefix_planning_actions':len(prefix),'charged_native_actions':len(prefix)+sum(t['reset_replay_actions']+t['post_handoff_policy_actions'] for t in timings),'episode_timings':timings,'phase_wall':phase_wall,'shared_start_wait_wall':start_wait_wall,'common_start_digest':start_digest,'shared_admin_wall':max(0.,phase_wall-prefix_wall-sum(t['episode_wall'] for t in timings))}
     if mode=='engineering':engineering_rows.append(timing);save(path,timing)
     else:save(path,{'world':world,'model':model_identity,'eligible':True,'common_exclusion':None,'before':before,'after':{a:g.to_json() for a,g in graphs.items()},'history':histories,'frozen':frozen if phase=='eval' else None,'arms':results,'timing':timing,'uniform_recipe':[20261118,world,stream,318 if phase=='acq' else 319]})
   if mode=='formal':save(block/'done.json',{'acq':40,'eval':100,'model':model_identity})
 report={'complete':True,'mode':mode,'worker':index,'seed':seed,'model':model_identity,'completed_policy_episodes':completed_episodes,'load_wall':load_wall,'timings':engineering_rows if mode=='engineering' else [],'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved(),'ten_public_fields':FIELDS,'results_suppressed_for_engineering':mode=='engineering'}
 save(HERE/mode/f'worker_{index}_complete.json',report)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=('engineering','formal'),required=True);parser.add_argument('--index',type=int,choices=(0,1),required=True);args=parser.parse_args()
 try:main(args.mode,args.index)
 except Exception as exc:
  import traceback
  save(HERE/args.mode/f'worker_{args.index}_failure.json',{'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()});raise
