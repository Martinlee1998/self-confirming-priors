"""Same actual expert histories, two labels per real pre-action; no training."""
import os,sys,time,json,hashlib,traceback
from pathlib import Path
import numpy as np
from runtime import HERE,FIELDS,NAMES,save,digest,REPO,V10,deadline_check
from native_teacher import Full22,NativeReadOnlyView,PlannerError
from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import _make_env,PC3PrefixPlanner,replay_prefix,HandoffError
from experiments.alpagd_rl.formal_20260810.q0_state_bank.planner import PinnedCrafterMechanicsView
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.live_adapter import LiveObservableAdapter
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.explore_teacher import ObservationConsistentTeacher
SMOKE='--engineering' in sys.argv
SHARD=int(sys.argv[sys.argv.index('--shard')+1]) if '--shard' in sys.argv else None
OUT=HERE/('engineering' if SMOKE else ('data' if SHARD is None else f'data/shard{SHARD}'));OUT.mkdir(parents=True,exist_ok=True)
SEEDS=list(range(31690000,31690016)) if SMOKE else list(range(31600000,31600512))
if SHARD is not None:
 assert not SMOKE and SHARD in (0,1)
 SEEDS=SEEDS[SHARD::2]
LIMIT=1500
def world(seed):
 start=time.monotonic();prefix_actions=[];rows=[];events=[];goals=[];teacher=None;h=None
 result={'seed':seed,'scored':False,'formal_training_data':not SMOKE,'native_action_limit_including_planning_and_replay':LIMIT,'prefix_planning_actions':0,'prefix_replay_action_charge':0,'teacher_actions':0,'goals':goals,'events':events,'failure':None}
 env=_make_env(seed)
 try:
  env.reset();view=PinnedCrafterMechanicsView(env._env)
  def planning_step(action):
   if len(prefix_actions)>=LIMIT:raise PlannerError('off_budget_native_limit')
   deadline_check();prefix_actions.append(int(action));return env.step(int(action))
  prefix=PC3PrefixPlanner(view,planning_step,horizon=LIMIT).prepare_handoff()
  assert tuple(prefix_actions)==prefix
 except (PlannerError,HandoffError) as exc:
  result['failure']='prefix:'+str(exc);return result
 finally:
  env.close();result['prefix_planning_actions']=len(prefix_actions)
 try:
  if 2*len(prefix)>LIMIT:raise PlannerError('no_budget_to_replay_same_prefix')
  # Replay cost is charged conservatively even on an early replay failure.
  result['prefix_replay_action_charge']=len(prefix)
  h=replay_prefix(seed,prefix,ordinal=0)
  initial={code:int(h.achievements[NAMES[code]]) for code in 'ABCDE'}
  assert all(v==0 for v in initial.values()) and h.inventory['wood']==4
  result['initial_target_counts']=initial
  result['prefix_actions17']=list(prefix)
  action_names=list(h.env._env.action_names);assert len(action_names)==17
  result['action_names17']=action_names
  adapter=LiveObservableAdapter();shadow=ObservationConsistentTeacher();prev=-1;code='A';age=0;first={}
  remaining=LIMIT-2*len(prefix)
  def step(action):
   nonlocal prev,age
   deadline_check();assert 0<=int(action)<17 and len(rows)<remaining
   observable=adapter.capture(h,prev_action=prev)
   shadow_decision=shadow.decide(observable,NAMES[code])
   row={'pixels':np.asarray(observable.pixels,dtype=np.uint8).copy(),'hud16':np.asarray(observable.inventory16,dtype=np.float32),'achieved22':np.asarray(observable.achieved22,dtype=np.float32),'prev_action':int(observable.prev_action),'prev_observable_achievement_delta':np.asarray(observable.public_event22,dtype=np.float32),'ego_delta':np.asarray(observable.ego_delta,dtype=np.float32),'facing':np.asarray(observable.facing,dtype=np.float32),'episode_boundary':len(rows)==0,'target_onehot5':np.eye(5,dtype=np.float32)['ABCDE'.index(code)],'normalized_target_age':np.float32(min(age,1000)/1000),'strong_labels':int(action),'shadow_labels':int(shadow_decision.action)}
   before=dict(h.achievements);response=h.step(int(action));rows.append(row);prev=int(action);age+=1
   hits=[c for c in 'ABCDE' if int(h.achievements[NAMES[c]])>int(before[NAMES[c]])]
   for c in hits:
    if c not in first:first[c]=len(rows)
   events.append({'step':len(rows),'requested':code,'action17':int(action),'action_name':action_names[int(action)],'shadow_action17':int(shadow_decision.action),'increments':hits,'first_hit_targets':[c for c in hits if first[c]==len(rows)],'done':bool(h.terminal)})
   return response
  teacher=Full22(NativeReadOnlyView(h.env._env),step,horizon=remaining)
  for code in 'ABCDE':
   age=0;before=int(h.achievements[NAMES[code]]);begin=len(rows)
   response=teacher.execute(NAMES[code]);after=int(h.achievements[NAMES[code]])
   goals.append({'target':code,'target_name':NAMES[code],'actions':len(rows)-begin,'before_count':before,'after_count':after,'new_increment_under_this_request':after>before,'achieved_before_request':before>0,'executor_response':response})
   if teacher.done or len(rows)>=remaining:break
  result['first_hit_steps']=first
  result['final_target_counts']={c:int(h.achievements[NAMES[c]]) for c in 'ABCDE'}
  result['all_five_achieved']=all(result['final_target_counts'][c]>0 for c in 'ABCDE')
  result['terminal']=bool(h.terminal)
  if rows:
   arrays={key:np.stack([row[key] for row in rows]) for key in FIELDS+('strong_labels','shadow_labels')}
   assert arrays['target_onehot5'].shape==(len(rows),5) and np.all(arrays['target_onehot5'].sum(-1)==1)
   assert arrays['strong_labels'].min()>=0 and arrays['strong_labels'].max()<17 and arrays['shadow_labels'].min()>=0 and arrays['shadow_labels'].max()<17
   assert set(arrays)==set(FIELDS)|{'strong_labels','shadow_labels'}
   np.savez_compressed(OUT/f'world_{seed}.npz',**arrays)
   result['public_input_shapes']={key:list(value.shape) for key,value in arrays.items()}
   result['input_contract_test_passed']=True
 except (PlannerError,HandoffError) as exc:result['failure']=str(exc)
 finally:
  if h is not None:h.close()
  result['teacher_actions']=len(rows)
  result['total_native_actions_charged']=result['prefix_planning_actions']+result['prefix_replay_action_charge']+len(rows)
  assert result['total_native_actions_charged']<=LIMIT
  result['elapsed_seconds']=time.monotonic()-start
 return result

def main():
 deadline_check()
 assert len(os.sched_getaffinity(0))==1 and set(os.sched_getaffinity(0))<={12,13}
 assert len(list(Path('/proc/self/task').iterdir()))==1
 assert digest(HERE/'PROTOCOL.md')=='e650a68d28eec03ccd1a0ab361b10133cac01a8a68c96f8f59d4cb6f275f1751'
 sources=[HERE/name for name in ('runtime.py','native_teacher.py','collect.py','train.py','evaluate_ordinary.py','PROTOCOL.md') if (HERE/name).exists()]
 sources += [V10/'four_controller_bc_pilot.py']+[REPO/'experiments/alpagd_rl/formal_20260810/pc3_v9_observation_consistent'/name for name in ('model.py','sequence.py','live_adapter.py','explore_teacher.py')]
 sources += [REPO/'experiments/alpagd_rl/formal_20260810/q0_state_bank/planner.py',REPO/'experiments/alpagd_rl/formal_20260810/training/models.py']
 save(OUT/'registry.json',{'seeds':SEEDS,'initialization_seeds':[29001101,29001102],'smoke':SMOKE,'native_action_cap':1500,'source_hashes':{str(p):digest(p) for p in sources},'shadow_updates':'exactly one decide() includes belief.observe(); no separate update','executed_actions':'strong only; prev_action actual strong','policy_input_whitelist':FIELDS,'affinity':list(os.sched_getaffinity(0))})
 results=[];parts=[]
 for seed in SEEDS:
  deadline_check()
  record=OUT/f'world_{seed}.json'
  if record.exists():row=json.loads(record.read_text())
  else:
   row=world(seed)
   if 'total_native_actions_charged' not in row:row['total_native_actions_charged']=row['prefix_planning_actions']+row['prefix_replay_action_charge']
   save(record,row)
  results.append(row)
  if row['teacher_actions']:
   with np.load(OUT/f'world_{seed}.npz',allow_pickle=False) as f:
    arrays={k:f[k] for k in f.files}
   n=row['teacher_actions'];assert len(arrays['strong_labels'])==len(arrays['shadow_labels'])==n
   assert arrays['prev_action'].tolist()==[-1]+arrays['strong_labels'][:-1].tolist()
   arrays['world_ids']=np.full(n,seed,dtype=np.int64)
   arrays['within_world_step']=np.arange(n,dtype=np.int64)
   parts.append(arrays)
  print(seed,row['teacher_actions'],row.get('final_target_counts'),row['failure'],flush=True)
 if not parts:raise RuntimeError('No actual transitions; no bank extension')
 corpus={key:np.concatenate([a[key] for a in parts],axis=0) for key in parts[0]}
 assert bool(corpus['episode_boundary'][0])
 np.savez_compressed(OUT/'corpus.npz',**corpus)
 hashes={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in corpus.items()}
 public_hash=hashlib.sha256(''.join(k+hashes[k] for k in FIELDS).encode()).hexdigest()
 counts={}
 targets=corpus['target_onehot5'].argmax(-1)
 for i,t in enumerate('ABCDE'):
  mask=targets==i
  counts[t]={'rows':int(mask.sum()),'strong':np.bincount(corpus['strong_labels'][mask],minlength=17).tolist(),'shadow':np.bincount(corpus['shadow_labels'][mask],minlength=17).tolist(),'disagreement':int((corpus['strong_labels'][mask]!=corpus['shadow_labels'][mask]).sum())}
 # Independent original tensorizer agreement on actual pre-action rows.
 import torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 from four_controller_bc_pilot import _tensorize_rows
 n=min(32,len(targets));raw=[]
 for i in range(n):
  raw.append({k:corpus[v][i] for k,v in [('pixels','pixels'),('inventory16','hud16'),('achieved22','achieved22'),('prev_action','prev_action'),('public_event22','prev_observable_achievement_delta'),('ego_delta','ego_delta'),('facing','facing')]})
 ref=_tensorize_rows(raw,targets=['ABCDE'[x] for x in targets[:n]],ages=corpus['normalized_target_age'][:n].tolist(),boundaries=corpus['episode_boundary'][:n].tolist(),labels=corpus['strong_labels'][:n].tolist(),episode_name='contract')['inputs']
 for key in FIELDS:assert np.array_equal(ref[key].numpy()[:,0],corpus[key][:n]),key
 save(OUT/'collection_complete.json',{'smoke':SMOKE,'maps_scheduled':len(SEEDS),'maps_started':sum('initial_target_counts' in r for r in results),'maps_with_rows':len(parts),'rows':len(targets),'total_native_actions_charged':sum(r['total_native_actions_charged'] for r in results),'source_hashes':{str(p):digest(p) for p in sources},'corpus_file_sha256':digest(OUT/'corpus.npz'),'array_hashes':hashes,'public_inputs_sha256':public_hash,'same_inputs_for_roles':True,'original_tensorizer_agreement':True,'per_target':counts})
if __name__=='__main__':
 try:main()
 except Exception as exc:
  save(OUT/'failure.json',{'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()});raise
