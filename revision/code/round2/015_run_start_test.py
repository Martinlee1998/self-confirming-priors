"""Locked fixed-request raw native vs PC-3 handoff sensitivity; CPU only."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
SRC=Path('/opt/evidence/pc3_v13_evidence_seeking_20260827/src')
sys.path.insert(0,str(SRC))
import run_evidence_seeking as base
import torch, crafter
import ruamel.yaml as yaml
yaml.safe_load=lambda x:yaml.YAML(typ='safe',pure=True).load(x)
from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import _make_env, PC3PrefixPlanner, replay_prefix, HandoffError
from experiments.alpagd_rl.formal_20260810.q0_state_bank.planner import PinnedCrafterMechanicsView, PlannerError
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.live_adapter import LiveObservableAdapter

# _make_env already installs the historical frozen deterministic patch: chunk
# tuples sorted on stable creation index before balancing. Do not double-sort
# live positions of stale members in its immutable chunk snapshots.
def sha(b):return hashlib.sha256(b).hexdigest()
def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False));tmp.replace(path)
class Raw:
    def __init__(self,seed):
        self.env=_make_env(seed);self.obs=self.env.reset();self.view=PinnedCrafterMechanicsView(self.env._env)
        self.achievements=dict(self.view.achievement_counts());assert self.env._env._step==0
    def observation(self):return self.obs
    def step(self,a):
        r=self.env.step(a);self.obs=r[0];self.achievements=dict(r[3]['achievements']);return r
    def close(self):self.env.close()
def start_info(h):
    return dict(rgb=sha(h.observation().tobytes()),ach=h.achievements,inventory=h.view.inventory(),
                position=list(map(int,h.view.player_position())),facing=list(map(int,h.view.player_facing())),native_step=int(h.env._env._step))
def make_prefix(s):
    env=_make_env(s);actions=[]
    try:
        env.reset();v=PinnedCrafterMechanicsView(env._env)
        def step(a):actions.append(int(a));return env.step(a)
        pp=PC3PrefixPlanner(v,step,horizon=9500).prepare_handoff();assert tuple(actions)==pp
        check=replay_prefix(s,pp);check.close();return pp,None,len(actions),len(pp)
    except (PlannerError,HandoffError) as exc:
        if str(exc) not in ('terminal_or_horizon','no_reachable_goal','PC-3 replay did not reach a live stepped handoff','PC-3 replay handoff qualification failed'):raise
        # A failed replay may have executed some actions; never count its unknown cost as zero.
        return None,str(exc),len(actions),None if isinstance(exc,HandoffError) else 0
    finally:env.close()
def trial(model,h,t,uniforms):
    state=start_info(h);assert not any(base._achievement_state(h.achievements).values())
    adapter=LiveObservableAdapter();hidden=model.initial_hidden(1,device=torch.device('cpu'));prev=-1
    first={k:None for k in base.TARGETS};hist=[];rewards=[];end='timeout';terminal=False
    with torch.inference_mode():
        for ix in range(1000):
            x=base._online_inputs(adapter.capture(h,prev_action=prev),target=t,age=float(np.float32(ix/1000)),episode_boundary=ix==0)
            pred=model(**x,hidden=hidden);prob=pred['policy_logits'][0,0].softmax(-1);hidden=pred['final_hidden'];assert torch.isfinite(hidden).all()
            prev=base._inverse_cdf(prob,float(uniforms[ix]));hist.append(prev)
            _,reward,done,_=h.step(prev);rewards.append(float(reward));terminal=bool(done)
            for k,on in base._achievement_state(h.achievements).items():
                if on and first[k] is None:first[k]=ix+1
            if terminal or first[t] is not None:
                end='target_hit' if first[t] is not None else 'terminal';break
    return dict(start=state,uniform_sha256=sha(uniforms[:1000].tobytes()),actions17=hist,steps=len(hist),native_return=sum(rewards),
                first_hit_steps=first,end=end,terminal=terminal,weights_updated=False)

def run(shard,smoke):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);os.sched_setaffinity(0,{[8,10,12,14][shard]})
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    out=HERE/('start_smoke_r2' if smoke else 'start_formal');out.mkdir(exist_ok=True)
    models={};hashes={}
    for c in range(2026081911,2026081915):
        f=base._checkpoint(c);hashes[str(c)]=sha(f.read_bytes());models[c]=base._final_checkpoint_model(checkpoint=f,controller_seed=c,device=torch.device('cpu')).eval()
    receipt=dict(checkpoints=hashes,runner=sha(Path(__file__).read_bytes()),historical_runner=sha(Path(base.__file__).read_bytes()),
                 torch=torch.__version__,affinity=sorted(os.sched_getaffinity(0)),lock=sha((HERE/'SECONDARY_LOCK.md').read_bytes()),cuda_visible=os.environ['CUDA_VISIBLE_DEVICES'])
    dest=out/f'receipt_{shard}.json'
    if dest.exists():assert json.loads(dest.read_text())==receipt
    else:save(dest,receipt)
    for seed in (range(41200990+shard,41200994,4) if smoke else range(41200000+shard,41200064,4)):
        file=out/f'world_{seed}.json'
        if file.exists():
            assert json.loads(file.read_text())['receipt']==receipt;continue
        pp,reason,plan_cost,check_cost=make_prefix(seed);world=dict(seed=seed,receipt=receipt,eligible=pp is not None,
            exclusion=reason,prefix=list(pp) if pp else None,planning_actions=plan_cost,qualification_replay_actions=check_cost,policy_replay_actions=0,rows=[])
        starts={};start=time.monotonic()
        for c,model in models.items():
            uniforms=base._uniforms(c,seed,0,22)
            for t in ('B','C'):
                for cond in (('native','pc3') if pp is not None else ('native',)):
                    h=Raw(seed) if cond=='native' else replay_prefix(seed,pp)
                    if cond=='pc3':world['policy_replay_actions']+=len(pp)
                    try:row=trial(model,h,t,uniforms)
                    finally:h.close()
                    if cond not in starts:starts[cond]=row['start']
                    else:assert starts[cond]==row['start']
                    world['rows'].append(dict(controller=c,target=t,condition=cond,**row))
        assert len(world['rows'])==(16 if pp is not None else 8)
        world['seconds']=time.monotonic()-start;save(file,world);print('world',seed,'eligible',pp is not None,'rows',len(world['rows']),'actions',sum(x['steps'] for x in world['rows']),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True,choices=range(4));p.add_argument('--smoke',action='store_true');a=p.parse_args();run(a.shard,a.smoke)
