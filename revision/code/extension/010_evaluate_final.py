"""CPU-only equal-stage measurement. Diagnostics: canonical competence only.
Primary (--primary):40 acquisition/100 eval worlds,2streams,P1/P2.
"""
import sys,os,json,time,copy,importlib.util,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SHARD=int(sys.argv[sys.argv.index('--shard')+1]) if '--shard' in sys.argv else None
if '--once' in sys.argv and SHARD is not None:
 import fcntl
 assert 0<=SHARD<16
 (ROOT/'shard_locks').mkdir(exist_ok=True)
 _shard_lock=(ROOT/'shard_locks'/f'final_bc_{SHARD}.lock').open('a')
 fcntl.flock(_shard_lock,fcntl.LOCK_EX)
 _already=ROOT/'comparable/final_bc'/f'primary_complete_shard{SHARD}.json'
 if _already.exists():
  _receipt=json.loads(_already.read_text());assert _receipt['complete'] and _receipt['shard']==SHARD
  raise SystemExit(0)
import numpy as np
import torch
PRIMARY=True
OLD=Path('${ORIGINAL_EXPERIMENTS_ROOT}')
sys.path[:0]=[str(OLD/'pc3_v10_real_20260820/src'),str(OLD/'alpagd-pc3-v9-observation-consistent-20260818-r1')]
import ruamel.yaml as yaml
yaml.safe_load=lambda text:yaml.YAML(typ='safe',pure=True).load(text)
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model import TargetFreeRecurrentPolicy
from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import open_arm_handoffs,HandoffError
from experiments.alpagd_rl.formal_20260810.q0_state_bank.planner import PlannerError
spec=importlib.util.spec_from_file_location('independent_measurement',OLD/'pc3_v13_evidence_seeking_20260827/src/run_evidence_seeking.py')
base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)
spec1=importlib.util.spec_from_file_location('independent_p1_measurement',OLD/'pc3_v15_p1_evidence_seeking_20260828/src/run_p1_evidence_seeking.py')
base1=importlib.util.module_from_spec(spec1);sys.modules[spec1.name]=base1;spec1.loader.exec_module(base1)
torch.set_num_threads(1);torch.set_num_interop_threads(1)
device=torch.device('cpu')
def write(path,row):
 path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_suffix(f'.{os.getpid()}.tmp');temp.write_text(json.dumps(row,indent=2));temp.replace(path)
def excluded_start(exc):
 return (isinstance(exc,PlannerError) and str(exc) in {'terminal_or_horizon','no_reachable_goal'}) or (isinstance(exc,HandoffError) and str(exc) in {'PC-3 prefix continued after terminal','PC-3 replay did not reach a live stepped handoff'})
def completion_name():return ('primary_complete' if PRIMARY else 'measurement_complete')+('' if SHARD is None else f'_shard{SHARD}')+'.json'
def evaluate(snapshot):
 for cell,checkpoint in enumerate(sorted(snapshot.glob('*.pt'))):
  state=torch.load(checkpoint,map_location='cpu',weights_only=False)
  model=TargetFreeRecurrentPolicy();model.load_state_dict(state['model']);model.eval()
  checkpoint_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
  for perturbation in ('P1','P2'):
   base=base1 if perturbation=='P1' else globals()['base']
   for stream in (0,1):
    shard=cell*4+(0 if perturbation=='P1' else 2)+stream
    if SHARD is not None and shard!=SHARD:continue
    out=ROOT/('primary_measurement' if PRIMARY else 'measurement')/snapshot.name/checkpoint.stem/perturbation/f'stream_{stream}'
    graphs={arm:base.v11.initial_graph('U',perturbation) for arm in ('N','ES')};history={}
    offset=(0 if perturbation=='P1' else 10000)+stream*1000
    # Canonical competence is measured first, before any repair acquisition.
    for phase,count in ([('canonical',100),('acquisition',40),('frozen',100)] if PRIMARY else [('canonical',4)]):
     for ordinal in range(count):
      world=((29100000 if phase=='acquisition' else 29200000) if PRIMARY else 29200000)+offset+ordinal
      path=out/phase/f'world_{world}.json'
      exclusion=ROOT/'common_prepolicy_exclusions'/f'world_{world}.json'
      if exclusion.exists():continue
      if path.exists():
       old=json.loads(path.read_text())
       if old['checkpoint_sha256']!=checkpoint_hash:raise RuntimeError('checkpoint identity drift')
       if phase=='acquisition':
        graphs={arm:base.v11.GraphState.from_json(old['graphs_after'][arm]) for arm in ('N','ES')};history=old['history_after']
       continue
      arms=('O',) if phase=='canonical' else ('N','ES') if phase=='acquisition' else ('F','N','ES')
      rng=np.random.default_rng(np.random.SeedSequence([20261118,world,stream]))
      target_u=rng.random(10001);action_u=rng.random(10001)
      try:prefix,handoffs=open_arm_handoffs(world,arms)
      except (PlannerError,HandoffError) as exc:
       if not excluded_start(exc):raise
       write(exclusion,{'world':world,'exception':type(exc).__name__,'reason':str(exc),'common_exclusion':True,'replacement':False,'policy_invoked':False});continue
      rows={}
      if phase=='frozen':rows['O']=json.loads((out/'canonical'/f'world_{world}.json').read_text())['arms']['O']
      try:
       for arm in arms:
        graph=base._initial_eval_graph(arm) if arm in ('O','F') else graphs[arm]
        mutable=phase=='acquisition'
        rows[arm]=base._run_arm(model=model,handoff=handoffs[arm],provider=base.v11.TargetProvider(graph if mutable else copy.deepcopy(graph),mutable=mutable),device=device,target_uniforms=target_u,action_uniforms=action_u,mode=arm,world=world,es_history=history if mutable and arm=='ES' else None,selection_mode=arm if mutable else 'ordinary')
      finally:
       for handoff in handoffs.values():handoff.close()
      write(path,{'phase':phase,'stage':snapshot.name,'checkpoint_sha256':checkpoint_hash,'controller':checkpoint.stem,'perturbation':perturbation,'stream':stream,'world':world,'horizon':10000,'prefix_actions':len(prefix),'arms':rows,'graphs_after':{arm:g.to_json() for arm,g in graphs.items()},'history_after':history,'optimizer_steps':0,'scope':'primary40/100 repair panel' if PRIMARY else 'canonical competence diagnostic only; no repair claim'})
      print(snapshot.name,checkpoint.stem,perturbation,stream,phase,world,flush=True)
 write(snapshot/completion_name(),{'complete':True,'outcome_selection':False,'shard':SHARD})
if '--smoke' in sys.argv:
 checkpoint=sorted((ROOT/'comparable/final_bc').glob('*.pt'))[0]
 state=torch.load(checkpoint,map_location='cpu',weights_only=False)
 model=TargetFreeRecurrentPolicy();model.load_state_dict(state['model']);model.eval()
 for perturbation,b in [('P1',base1),('P2',base)]:
  b.HORIZON=16;world=29900000+(0 if perturbation=='P1' else 1)
  prefix,hs=open_arm_handoffs(world,('O','F','N','ES'));rows={}
  try:
   for arm in hs:
    graph=b._initial_eval_graph(arm) if arm in ('O','F') else b._initial_corrupt_graph()
    rows[arm]=b._run_arm(model=model,handoff=hs[arm],provider=b.v11.TargetProvider(graph,mutable=arm in ('N','ES')),device=device,target_uniforms=np.full(17,.37),action_uniforms=np.full(17,.61),mode=arm,world=world,es_history={} if arm=='ES' else None,selection_mode=arm if arm in ('N','ES') else 'ordinary')
  finally:
   for h in hs.values():h.close()
  write(ROOT/'smoke'/f'{perturbation}.json',{'scored':False,'world':world,'source_updates':state['updates'],'arms':rows,'fixture':b.__file__})
 raise SystemExit(0)
if '--once' in sys.argv:
 evaluate(ROOT/'comparable/final_bc');raise SystemExit(0)
deadline=time.monotonic()+72*3600
tags=['final_bc']
while time.monotonic()<deadline:
 for tag in tags:
  snapshot=ROOT/'comparable'/tag
  if (snapshot/'ready.json').exists() and not (snapshot/completion_name()).exists():evaluate(snapshot)
 time.sleep(30)


