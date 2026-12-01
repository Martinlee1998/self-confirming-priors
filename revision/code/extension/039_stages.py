"""Actual original-kernel DAgger/PPO extension after complete shared BC.

Only new identities/world namespace and public training target priority differ.
Canonical target-channel encoding stays ABCDE in BOTH conditions.
"""
import os,sys,json,shutil,time,hashlib,argparse
from pathlib import Path
OLD=Path('${ORIGINAL_EXPERIMENTS_ROOT}/pc3_v10_real_20260820')
sys.path[:0]=[str(OLD/'src'),'${ORIGINAL_EXPERIMENTS_ROOT}/alpagd-pc3-v9-observation-consistent-20260818-r1']
import torch
from collections import Counter
import four_controller_bc_pilot as bc
SEEDS=(2026111801,2026111802)
loader=bc._load_r2_bc_identity
def sampler_loader():
 sampler=loader();sampler.__globals__['CONTROLLER_SEEDS']=SEEDS
 return sampler
bc._load_r2_bc_identity=sampler_loader
bc.CONTROLLER_SEEDS=SEEDS
import four_controller_dagger_round0 as r0
import four_controller_dagger_round1 as r1
import four_controller_ppo as ppo
from priority_overrides import patch_dagger,patch_wiring,patch_ppo
ROOT=Path(__file__).resolve().parent
def record(event):
 with (ROOT/'stages_progress.jsonl').open('a') as f:f.write(json.dumps({'time':time.time(),**event})+'\n')
def completed_stages():
 path=ROOT/'stages_progress.jsonl'
 if not path.exists():return set()
 return {(row['stage'],row['seed'],row['priority'],row.get('ppo_cap'))
         for line in path.read_text().splitlines()
         if (row:=json.loads(line)).get('event')=='stage_complete'}

def run(*,resume_progress=False,prefix_cache=None):
 proof=json.loads((ROOT/'priority_smoke.json').read_text())
 if not proof['passed'] or proof['override_file_sha256']!=hashlib.sha256((ROOT/'priority_overrides.py').read_bytes()).hexdigest():raise RuntimeError('No current passing actual-trajectory priority smoke; no DAgger/PPO promotion')
 torch.set_num_threads(8);torch.set_num_interop_threads(2)
 torch.cuda.set_per_process_memory_fraction(.85)
 for module in (r0,r1,r1.KERNEL,ppo):
  module.CONTROLLER_SEEDS=SEEDS
  module._load_r2_bc_identity=sampler_loader
  module.DEVELOPMENT_WORLD_BASE=25000000 if module is not ppo else 25100000
 schedule=[('dagger_r0',r0,None),('dagger_r1',r1,None)]+[('ppo',ppo,cap) for cap in range(64,2561,64)]
 assert 512 in [cap for _,_,cap in schedule]
 done=completed_stages() if resume_progress else set()
 if prefix_cache is not None:
  from prefix_cache_runtime import install
  prefix_cache=Path(prefix_cache).resolve(strict=True)
  record({'event':'prefix_cache_runtime_start','pid':os.getpid(),'cache':str(prefix_cache),
          'resume_progress':resume_progress,'training_budget_changed':False})
 for name,module,cap in schedule:
  tag=name if cap is None else f'ppo_{cap:04d}'
  snapshot=ROOT/'comparable'/tag
  if resume_progress and (snapshot/'ready.json').is_file():
   receipt=json.loads((snapshot/'ready.json').read_text())
   if receipt['event']!='all_cells_equal_stage' or receipt['stage']!=name or receipt['ppo_cap']!=cap:
    raise RuntimeError('Existing equal-stage receipt does not match schedule')
   if not all((snapshot/f'{priority}_{seed}.pt').is_file() and (name,seed,priority,cap) in done
              for seed in SEEDS for priority in ('ABCDE','BACDE')):
    raise RuntimeError('Existing equal-stage snapshot is incomplete')
   continue
  for seed,priority in [(s,p) for s in SEEDS for p in ('ABCDE','BACDE')]:
   if (name,seed,priority,cap) in done:continue
   # Only the actual public target-generation rule changes, NOT observation
   # encodings, optimization, worlds, random seeds, or environment action cap.
   def frontier(achievements):
    return next((code for code in priority if int(achievements.get(bc.TEACHER_TARGETS[code],0))<=0),None)
   r0._frontier_target=frontier;r1.KERNEL._frontier_target=frontier
   ppo._frontier_target=lambda achieved:frontier(dict(zip(ppo.CANONICAL_ACHIEVEMENT_IDS,achieved)))
   patches=patch_dagger(r0,priority)+patch_dagger(r1.KERNEL,priority)+patch_wiring(r1,priority)+patch_ppo(ppo,priority)
   if prefix_cache is not None:install(ppo,prefix_cache)
   if patches:record({'event':'extension_only_priority_override','priority':priority,'patches':patches})
   output=ROOT/priority
   source=ROOT/'shared_bc'/f'controller_{seed}'/'bc_latest.pt'
   state=torch.load(source,map_location='cpu',weights_only=False)
   if state['completed_updates']!=30000:raise RuntimeError('incomplete shared BC; no promotion')
   dest=output/f'controller_{seed}'/'bc_latest.pt';dest.parent.mkdir(parents=True,exist_ok=True)
   if not dest.exists():shutil.copy2(source,dest)
   record({'event':'branch_start','seed':seed,'priority':priority,'shared_bc_sha256':hashlib.sha256(source.read_bytes()).hexdigest()})
   if True:
    if cap is not None:
     ppo.PPO_ROLLOUTS=cap
     ppo.PPO_STEPS_PER_CONTROLLER=cap*4096
    args=['--output-root',str(output),'--controllers',str(seed),'--resume','--device','cuda']
    record({'event':'stage_start','stage':name,'seed':seed,'priority':priority,'ppo_cap':cap})
    if module.main(args)!=0:raise RuntimeError(f'{name} failed; preserve all artifacts, do not promote')
    record({'event':'stage_complete','stage':name,'seed':seed,'priority':priority,'ppo_cap':cap,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved()})
    if name.startswith('dagger'):
     round_index=0 if name=='dagger_r0' else 1
     data=torch.load(output/f'controller_{seed}'/f'dagger_round_{round_index}'/'dataset.pt',map_location='cpu',weights_only=False)
     targets=Counter();teachers=Counter();behaviors=Counter();transitions=Counter()
     for attempt in data['rollouts']:
      previous=None
      for row in attempt['trajectory']:
       target=row['current_target'];targets[target]+=1
       teachers[f"{target}:{row['teacher_action']}"]+=1
       behaviors[f"{target}:{row['learner_action']}"]+=1
       if previous!=target:transitions[f'{previous}->{target}']+=1
       previous=target
     record({'event':'actual_exposure_audit','stage':name,'seed':seed,'priority':priority,'targets':dict(targets),'teacher_commands':dict(teachers),'behavior_commands':dict(behaviors),'target_transitions':dict(transitions),'actual_actions':sum(targets.values())})
     del data
  # Release ONLY an equal-stage snapshot containing all four cells. Later
  # partially advanced latest checkpoints are never substituted at deadline.
  snapshot.mkdir(parents=True,exist_ok=True)
  for seed,priority in [(s,p) for s in SEEDS for p in ('ABCDE','BACDE')]:
   filename=f'{name}_latest.pt' if cap is None else 'ppo_latest.pt'
   source=ROOT/priority/f'controller_{seed}'/filename
   if cap is not None:
    value=torch.load(source,map_location='cpu',weights_only=False)
    if (value['controller_seed']!=seed or value['completed_rollouts']!=cap
        or value['global_environment_steps']!=cap*4096 or value['optimizer_steps']!=cap*32):
     raise RuntimeError('Latest checkpoint does not match exact comparable-stage budget')
    del value
   shutil.copy2(source,snapshot/f'{priority}_{seed}.pt')
  receipt={'event':'all_cells_equal_stage','stage':name,'ppo_cap':cap,'snapshot':str(snapshot),'selection':'fixed budget, never performance'}
  (snapshot/'ready.json').write_text(json.dumps(receipt,indent=2));record(receipt)

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--resume-progress',action='store_true')
 parser.add_argument('--prefix-cache',type=Path)
 args=parser.parse_args()
 import fcntl
 with (ROOT/'stages_owner.lock').open('a+') as owner:
  fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
  run(resume_progress=args.resume_progress,prefix_cache=args.prefix_cache)

if __name__=='__main__':main()
