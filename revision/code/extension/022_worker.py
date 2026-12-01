"""One seed/two frozen courses; all four policies share pre-action admission."""
import argparse,copy,hashlib,inspect,json,os,time,traceback
from runtime import HERE,CANONICAL,SEEDS,COURSES,PRIORS,STREAMS,ACQ,EVAL,FIELDS,fixtures,save,sha,arm_alarm,deadline_check
from selector import instrument

def main(index):
 arm_alarm();assert set(os.sched_getaffinity(0))=={24+2*index}
 bases=fixtures()
 import numpy as np
 import torch
 from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model import TargetFreeRecurrentPolicy
 from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import plan_prefix,replay_prefix,assert_equal_handoff,HandoffError
 from experiments.alpagd_rl.formal_20260810.q0_state_bank.planner import PlannerError
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.28)
 device=torch.device('cuda');seed=SEEDS[index];models={};identities={};versions={}
 for course in COURSES:
  folder=(CANONICAL if course=='ABCDE' else HERE)/'models'/f'{seed}_strong'
  receipt=json.loads((folder/'complete.json').read_text());assert receipt['updates']==4000 and receipt['parent'] is None
  corpus=json.loads(((CANONICAL if course=='ABCDE' else HERE)/'data/collection_complete.json').read_text())
  assert receipt['public_inputs_sha256']==corpus['public_inputs_sha256']
  assert sha(folder/'checkpoint.pt')==receipt['checkpoint_sha256']
  state=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False)
  assert state['seed']==seed and state['role']=='strong' and state['updates']==4000 and state['parent'] is None
  assert state['initial_sha256']==receipt['initial_sha256'] and state['public_inputs_sha256']==receipt['public_inputs_sha256']
  assert len(state['optimizer']['state'])==72 and all(int(v['step'])==4000 for v in state['optimizer']['state'].values())
  model=TargetFreeRecurrentPolicy();model.load_state_dict(state['model'],strict=True);del state
  assert set(inspect.signature(model.forward).parameters)==set(FIELDS)|{'hidden'}
  model=model.eval().to(device)
  for parameter in model.parameters():parameter.requires_grad_(False)
  models[course]=model;versions[course]=tuple(p._version for p in model.parameters())
  identities[course]={'seed':seed,'course':course,'updates':4000,'checkpoint_sha256':receipt['checkpoint_sha256'],'initial_sha256':receipt['initial_sha256'],'public_inputs_sha256':receipt['public_inputs_sha256']}
 assert identities['ABCDE']['initial_sha256']==identities['BACDE']['initial_sha256']
 def allowed(e):return (isinstance(e,PlannerError) and str(e) in {'terminal_or_horizon','no_reachable_goal'}) or (isinstance(e,HandoffError) and str(e) in {'PC-3 prefix continued after terminal','PC-3 replay did not reach a live stepped handoff'})
 completed=0
 for prior in PRIORS:
  base=bases[prior]
  for stream in STREAMS:
   blocks={c:HERE/'formal'/f'{seed}_{c}_{prior}_{stream}' for c in COURSES}
   graphs={c:{a:base._initial_corrupt_graph() for a in ACQ} for c in COURSES};history={c:{a:{} for a in ACQ} for c in COURSES};frozen={}
   for phase,arms,count in [('acq',ACQ,40),('eval',EVAL,100)]:
    if phase=='eval':
     for course in COURSES:
      frozen[course]={**{a:g.to_json() for a,g in graphs[course].items()},'O':base._initial_eval_graph('O').to_json(),'fixed_wrong':base._initial_eval_graph('F').to_json()}
      save(blocks[course]/'freeze.json',{'graphs':frozen[course],'history':history[course],'model':identities[course]})
    for ordinal in range(count):
     deadline_check();world=(32000000 if phase=='acq' else 32100000)+(10000 if prior=='P2' else 0)+stream*1000+ordinal
     before={c:{a:g.to_json() for a,g in graphs[c].items()} for c in COURSES}
     handoffs={};reset_wall={};prefix=None;prefix_start=time.monotonic();prefix_wall=None;start_error=None;digest=None
     try:
      prefix=plan_prefix(world);prefix_wall=time.monotonic()-prefix_start
      for pos,(course,arm) in enumerate((c,a) for c in COURSES for a in arms):
       tick=time.monotonic();handoffs[course,arm]=replay_prefix(world,prefix,ordinal=pos);reset_wall[course,arm]=time.monotonic()-tick
      reference=next(iter(handoffs.values()))
      for h in handoffs.values():assert_equal_handoff(reference,h)
      rng=reference.environment_rng
      payload=json.dumps({'inventory':reference.inventory,'achievements':reference.achievements,'position':reference.player_position,'facing':reference.player_facing,'time':reference.environment_time,'health':reference.health,'rng':[rng[0],rng[1].tolist(),int(rng[2]),int(rng[3]),float(rng[4])]},sort_keys=True).encode()
      digest=hashlib.sha256(reference.observation().tobytes()+reference.semantic.tobytes()+payload).hexdigest()
     except (PlannerError,HandoffError) as exc:
      if not allowed(exc):
       for h in handoffs.values():h.close()
       raise
      start_error={'type':type(exc).__name__,'reason':str(exc),'before_policy':True}
     except BaseException:
      for h in handoffs.values():h.close()
      raise
     start_record={'eligible':start_error is None,'digest':digest,'error':start_error,'courses_checked':list(COURSES),'arm_handoffs_checked':len(handoffs)}
     starts=HERE/'formal/shared_starts'/f'{phase}_{world}';save(starts/f'{index}.json',start_record)
     try:
      while not all((starts/f'{j}.json').exists() for j in (0,1)):deadline_check();time.sleep(.02)
      peers=[json.loads((starts/f'{j}.json').read_text()) for j in (0,1)]
      if any(not peer['eligible'] for peer in peers):
       exclusion={'world':world,'phase':phase,'common_to_all_four_policies_and_arms':True,'policy_invoked':False,'start_reports':peers}
       save(HERE/'formal/shared_exclusions'/f'{phase}_{world}.json',exclusion)
       for course in COURSES:
        save(blocks[course]/f'{phase}_{world}.json',{'world':world,'model':identities[course],'eligible':False,'common_exclusion':exclusion,'before':before[course],'after':before[course],'history':history[course],'frozen':frozen[course] if phase=='eval' else None,'arms':{},'native_prefix_cost_unknown_on_failed_start':True})
       continue
      assert peers[0]['digest']==peers[1]['digest'],'unequal across four policies: integrity failure'
      assert all(p['arm_handoffs_checked']==2*len(arms) for p in peers)
      rng=np.random.default_rng(np.random.SeedSequence([20261118,world,stream,320 if phase=='acq' else 321]));tu=rng.random(10001);au=rng.random(10001)
      uniforms=HERE/'formal/uniforms';uniforms.mkdir(parents=True,exist_ok=True);temp=uniforms/f'{phase}_{world}.{os.getpid()}.npz';np.savez(temp,target=tu,action=au);temp.replace(uniforms/f'{phase}_{world}.npz')
      for course in COURSES:
       results={};timings=[]
       for arm in arms:
        deadline_check();tick=time.monotonic();graph=graphs[course][arm] if phase=='acq' else base.v11.GraphState.from_json(frozen[course][arm]);graph_before=graph.to_json()
        provider=base.v11.TargetProvider(graph,mutable=phase=='acq');enabled=phase=='acq' and arm!='N';original=base._select_target;calls=[]
        if enabled:original,selected,calls=instrument(base,'G' if arm=='G' else 'E');base._select_target=selected
        try:
         result=base._run_arm(model=models[course],handoff=handoffs[course,arm],provider=provider,device=device,target_uniforms=tu,action_uniforms=au,mode='ES' if enabled else 'O' if arm=='O' else 'F' if arm=='fixed_wrong' else 'N',world=world,es_history=history[course][arm] if enabled else None,selection_mode=None if enabled else 'ordinary')
        finally:base._select_target=original
        torch.cuda.synchronize();actions=sum(result['target_action_counts'].values());assert 0<actions<=10000 and result['optimizer_steps']==0
        assert versions[course]==tuple(p._version for p in models[course].parameters())
        assert not any(c.get('neutral_follow') for c in result['es_challenges'])
        if arm=='G' and phase=='acq':assert calls and calls[0]['ordinary_gate'] and calls[0]['chosen_pair'] is None and not any(c['ordinary_gate'] for c in calls[1:])
        if phase=='eval':assert graph.to_json()==graph_before and not result['es_challenges']
        else:
         for i,a in enumerate('ABCDE'):
          for j,b in enumerate('ABCDE'):
           h=result['first_hit_steps'];seen=i!=j and h[a] is not None and h[b] is not None;idx=i*5+j
           assert graph.alpha[idx]==graph_before['alpha'][idx]+int(seen and h[a]<h[b])
           assert graph.beta[idx]==graph_before['beta'][idx]+int(seen and h[b]<h[a])
        completed+=1;results[arm]={**result,'decisions':calls}
        timings.append({'arm':arm,'reset_replay_actions':len(prefix),'post_handoff_policy_actions':actions,'reset_replay_wall':reset_wall[course,arm],'policy_wall':time.monotonic()-tick})
       save(blocks[course]/f'{phase}_{world}.json',{'world':world,'model':identities[course],'eligible':True,'common_exclusion':None,'before':before[course],'after':{a:g.to_json() for a,g in graphs[course].items()},'history':history[course],'frozen':frozen[course] if phase=='eval' else None,'arms':results,'timing':{'shared_prefix_wall':prefix_wall,'prefix_planning_actions':len(prefix),'prefix_shared_across_courses':True,'episode_timings':timings,'common_start_digest':digest},'uniform_recipe':[20261118,world,stream,320 if phase=='acq' else 321]})
     finally:
      for h in handoffs.values():h.close()
   for course in COURSES:save(blocks[course]/'done.json',{'acq':40,'eval':100,'model':identities[course]})
 for course in COURSES:
  folder=(CANONICAL if course=='ABCDE' else HERE)/'models'/f'{seed}_strong'
  assert sha(folder/'checkpoint.pt')==identities[course]['checkpoint_sha256']
  assert versions[course]==tuple(p._version for p in models[course].parameters())
 save(HERE/f'formal/worker_{index}_complete.json',{'complete':True,'worker':index,'seed':seed,'courses':identities,'completed_policy_episodes':completed,'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved(),'checkpoint_files_and_parameter_versions_unchanged':True})

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--index',type=int,choices=(0,1),required=True);a=p.parse_args()
 try:main(a.index)
 except BaseException as exc:save(HERE/f'formal/worker_{a.index}_failure.json',{'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()});raise
