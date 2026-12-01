"""Five-target DTC engine; use the unmodified recurrent inference and prefix transport."""
import hashlib
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ARCH=Path(os.environ['MEND_EXPERIMENT_ROOT'])
MATCHED=Path(os.environ.get('D_MATCHED_ENGINE', HERE/'matched_source'))
sys.path.insert(0,str(MATCHED))
import run as m
import numpy as np
import torch

ACTORS=(*m.CONTROLLERS,29001101,29001102)
ARMS=('N100','DTC100','N1000','DTC1000')
STREAMS=(401,402)
OLD_UNIFORMS=m.uniform_set
ORIGINAL_LANE=m.Lane

def uniform_set(actor,world,stream,phase):
    return OLD_UNIFORMS(42300001,world,stream,phase)

def load_actor(actor):
    assert actor in ACTORS
    base=m.BASE['P2']
    if actor in m.CONTROLLERS:
        path=base._checkpoint(actor)
        model=base._final_checkpoint_model(checkpoint=path,controller_seed=actor,device=torch.device('cuda'))
        role='canonical_original_PPO'
    else:
        from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model import TargetFreeRecurrentPolicy
        path=ARCH/'neucom_20261118_strong_course_bundle/revision_neucom_20261118_extension/experiments/teacher_coverage_extension/models'/f'{actor}_strong/checkpoint.pt'
        ck=torch.load(path,map_location='cpu',weights_only=False)
        assert ck['seed']==actor and ck['updates']==4000 and ck['role']=='strong' and ck['parent'] is None
        model=TargetFreeRecurrentPolicy()
        model.load_state_dict(ck['model'],strict=True)
        model=model.cuda()
        role='canonical_fullmap_teacher_BC4000'
    model.eval()
    for par in model.parameters():par.requires_grad_(False)
    return model,dict(actor=actor,role=role,path=str(path),sha256=m.sha(path))

def frontier(graph,mask,blocker,targets):
    return [t for j,t in enumerate(targets) if not mask[t] and
            [s for i,s in enumerate(targets) if i!=j and not mask[s] and graph.probability(i,j)>.5]==[blocker]]

def pick(options,u):
    return options[min(int(u*len(options)),len(options)-1)]

class Lane(ORIGINAL_LANE):
    def __init__(self,base,handoff,arm,phase,data,history,uniforms,world):
        self.window_limit=1000 if arm.endswith('1000') else 100
        self.dtc=arm.startswith('DTC') and phase=='acq'
        self.windows=[];self.actions=[]
        self.last_ordinary_timeout=None
        super().__init__(base,handoff,arm,phase,data,history,uniforms,world)

    def reselect(self):
        T=self.base.TARGETS
        bits=tuple(self.achieved[t] for t in T)
        ordinary=self.provider.distribution(self.achieved,0)
        support=[t for t,v in zip(T,ordinary) if v>0]
        previous=self.last_ordinary_timeout
        eligible=frontier(self.provider.graph,self.achieved,previous,T) if previous is not None else []
        u=float(self.uniforms[0][self.step])
        challenge=bool(self.dtc and eligible)
        self.target=pick(eligible,u) if challenge else self.provider.select(self.achieved,0,u)
        self.last_ordinary_timeout=None
        if self.target is None:
            self.done=True;self.stop='ALL_TARGETS_COMPLETE';return
        self.current=dict(start_step=self.step,start_mask=bits,target=self.target,
            ordinary_support=support,preceding_qualifying_timeout=previous,frontier=eligible,
            challenge=challenge,target_uniform=u)
        self.decisions.append([self.step,self.base._mask_key(self.achieved),self.target,challenge])

    def advance(self,cdf):
        action=min(int(np.searchsorted(cdf,self.uniforms[1][self.step],side='right')),16)
        self.actions.append(action)
        _,reward,done,_=self.handoff.step(action)
        self.reward+=float(reward);self.previous=action;self.counts[self.target]+=1
        self.age+=1;self.window+=1;self.step+=1
        T=self.base.TARGETS
        self.achieved=self.base._achievement_state(self.handoff.achievements)
        new=[t for t in T if self.achieved[t] and self.hits[t] is None]
        for t in new:
            self.hits[t]=self.step
            if self.provider.mutable:self.provider.observe_first_hit(t,tuple(self.order))
        self.order.extend(new)
        self.terminal=bool(done) or bool(self.handoff.terminal)
        full=self.window==self.window_limit
        timeout=full and self.target not in new and not self.terminal
        if self.target in new or full or self.terminal or self.step==m.HORIZON:
            if full or self.terminal:self.flush('terminal' if self.terminal else 'window')
            end=tuple(self.achieved[t] for t in T)
            qual=bool(timeout and not self.current['challenge'] and tuple(self.current['start_mask'])==end)
            self.windows.append(dict(self.current,actions=self.window,end_step=self.step,end_mask=end,
                timeout=timeout,qualifying_ordinary_timeout=qual,target_hit=self.target in new))
            self.last_ordinary_timeout=self.target if qual else None
            self.age=self.window=0
            if self.terminal:
                self.done=True;self.stop='E_HIT' if self.achieved['E'] else 'TERMINAL'
            elif self.step==m.HORIZON:
                self.done=True;self.stop='HORIZON'
            else:self.reselect()
        if self.done:self.flush('world_end')

    def outcome(self):
        assert self.done and self.step==len(self.actions)==sum(x['actions'] for x in self.windows)
        assert self.step==sum(self.counts.values())
        depth=self.base._canonical_depth(self.achieved)
        return dict(step_count=self.step,stop_reason=self.stop,actions=self.actions,windows=self.windows,
            final_achievements=self.achieved,first_hit_steps=self.hits,first_hit_order=self.order,
            canonical_prefix_depth=depth,R=depth/5,native_return=self.reward,target_action_counts=self.counts,
            challenges=sum(w['challenge'] for w in self.windows),
            challenge_actions=sum(w['actions'] for w in self.windows if w['challenge']),
            optimizer_steps=0,updates=self.updates)

def setup():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    m.ensure_sources();m.ACQ=m.EVAL=ARMS;m.CHALLENGE_ARMS=();m.Lane=Lane;m.uniform_set=uniform_set

def uniform_digests(actor,world,stream,phase):
    return [hashlib.sha256(x.tobytes()).hexdigest() for x in uniform_set(actor,world,stream,phase)[:2]]
