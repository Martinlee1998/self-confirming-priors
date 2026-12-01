"""Same-device Study2-bank S/N/fixed-U with one live batched CUDA model."""
import argparse
import copy
import json
import os
from pathlib import Path
import time

import numpy as np
from run_dtc import load_base
base=load_base('P2'); v11=base.v11
import torch
from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import open_arm_handoffs
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.live_adapter import LiveObservableAdapter


class Lane:
    def __init__(self, handoff, graph, arm, mutable, tu, au):
        self.handoff,self.graph,self.arm=handoff,graph,arm
        self.provider=v11.TargetProvider(graph,mutable=mutable)
        self.tu,self.au=tu,au
        self.adapter=LiveObservableAdapter()
        self.achieved=base._achievement_state(handoff.achievements)
        self.hits={t:None for t in base.TARGETS};self.order=[]
        self.target=self.select(0);self.previous=-1;self.age=0;self.window=0;self.step=0
        self.actions={t:0 for t in base.TARGETS};self.reward=0.;self.done=False
        self.selection_events=[dict(step=0,target=self.target,distribution=self.distribution())]
        self.stop='HORIZON';self.update_events=[]

    def distribution(self):
        if self.arm=='U':
            n=sum(not self.achieved[t] for t in base.TARGETS)
            return [0. if self.achieved[t] or not n else 1/n for t in base.TARGETS]
        return list(self.provider.distribution(self.achieved,0))

    def select(self,step):
        if self.arm=='U':
            unfinished=[t for t in base.TARGETS if not self.achieved[t]]
            return unfinished[min(int(float(self.tu[step])*len(unfinished)),len(unfinished)-1)] if unfinished else None
        return self.provider.select(self.achieved,0,float(self.tu[step]))

    def inputs(self):
        return base._online_inputs(self.adapter.capture(self.handoff,prev_action=self.previous),target=self.target,
            age=float(np.float32(min(self.age,1000)/1000)),episode_boundary=self.step==0)

    def advance(self,probabilities):
        action=base._inverse_cdf(probabilities,float(self.au[self.step]))
        _,reward,done,_=self.handoff.step(action)
        self.reward+=float(reward);self.previous=action;self.actions[self.target]+=1
        self.age+=1;self.window+=1;self.step+=1
        after=base._achievement_state(self.handoff.achievements)
        new=[t for t in base.TARGETS if after[t] and self.hits[t] is None]
        for t in new:
            self.hits[t]=self.step
            self.provider.observe_first_hit(t,tuple(self.order))
        self.order.extend(new)
        terminal=bool(done) or bool(self.handoff.terminal)
        self.achieved=after
        if terminal or self.window==1000:
            self.update_events.append(dict(step=self.step,**self.provider.update()))
        if terminal:
            self.done=True;self.stop='E_HIT' if after['E'] else 'TERMINAL'
        elif self.target in new or self.window==1000:
            self.target=self.select(self.step);self.window=self.age=0
            self.selection_events.append(dict(step=self.step,target=self.target,distribution=self.distribution()))
            if self.target is None:self.done=True;self.stop='ALL_TARGETS_COMPLETE'
        if self.step==10000:self.done=True

    def result(self):
        return dict(step_count=self.step,stop_reason=self.stop,first_hit_steps=self.hits,first_hit_order=self.order,
            final_achievements=self.achieved,target_action_counts=self.actions,R=base._canonical_depth(self.achieved)/5,
            native_return=self.reward,selection_events=self.selection_events,update_events=self.update_events,optimizer_steps=0)


def run_batch(model,lanes):
    hidden=model.initial_hidden(len(lanes),device=torch.device('cuda'))
    started=time.monotonic();steps=0
    with torch.no_grad():
        while True:
            indices=[i for i,lane in enumerate(lanes) if not lane.done]
            if not indices:break
            inputs=[lanes[i].inputs() for i in indices]
            batch={k:torch.cat([row[k] for row in inputs],dim=1).cuda() for k in inputs[0]}
            output=model(**batch,hidden=hidden[indices])
            if not torch.isfinite(output['policy_logits']).all() or not torch.isfinite(output['final_hidden']).all():
                raise RuntimeError('nonfinite batched policy')
            hidden[indices]=output['final_hidden']
            probabilities=output['policy_logits'][0].softmax(-1).cpu()
            for j,i in enumerate(indices):lanes[i].advance(probabilities[j])
            steps+=len(indices)
    torch.cuda.synchronize()
    return dict(wall_seconds=time.monotonic()-started,environment_actions=steps,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--controller',type=int,choices=[2026081911,2026081912,2026081913,2026081914])
    args=p.parse_args()
    torch.set_num_threads(2)
    controllers=([2026081911] if args.smoke else
                 ([args.controller] if args.controller is not None else [2026081911,2026081912,2026081913,2026081914]))
    contexts=[('P1',0)] if args.smoke else [(prior,s) for prior in ['P1','P2'] for s in [0,1]]
    for controller in controllers:
        model=base._final_checkpoint_model(checkpoint=base._checkpoint(controller),controller_seed=controller,device=torch.device('cuda'));model.eval()
        graphs={(prior,s):{'S':v11.initial_graph('D',prior),'N':v11.initial_graph('U',prior),'U':v11.initial_graph('D',prior)} for prior,s in contexts}
        for phase,total in [('acquisition',40),('evaluation',1 if args.smoke else 100)]:
            for offset in range(total):
                lanes=[];jobs=[]
                for prior,s in contexts:
                    world=v11._worlds(prior,phase)[offset]
                    path=args.root/'output'/prior/f'controller_{controller}'/f'stream_{s}'/phase/f'world_{world}.json'
                    if path.exists():
                        old=json.loads(path.read_text());assert old['identity']==[prior,controller,s,world]
                        if phase=='acquisition':graphs[(prior,s)]={arm:v11.GraphState.from_json(g) for arm,g in old['graphs_after'].items()}
                        continue
                    _,hands=open_arm_handoffs(world,('S','N','U'))
                    kind=11 if phase=='acquisition' else 21
                    tu=v11._uniforms(controller,world,s,kind);au=v11._uniforms(controller,world,s,kind+1)
                    before={arm:g.to_json() for arm,g in graphs[(prior,s)].items()}
                    group=[]
                    for arm in ['S','N','U']:
                        graph=graphs[(prior,s)][arm]
                        lane=Lane(hands[arm],graph,arm,phase=='acquisition' and arm!='U',tu,au)
                        lanes.append(lane);group.append(lane)
                    jobs.append((path,[prior,controller,s,world],before,group))
                if not lanes:continue
                try:
                    cost=run_batch(model,lanes)
                    for path,identity,before,group in jobs:
                        after={lane.arm:lane.graph.to_json() for lane in group}
                        assert after['U']==before['U']
                        if phase=='evaluation':assert after==before
                        value=dict(schema='neucom-study2-S-N-fixed-U-batched-cuda-v1',phase=phase,identity=identity,
                            arms={lane.arm:lane.result() for lane in group},graphs_before=before,graphs_after=after,
                            shared_batch_cost=cost,shared_batch_rows=len(jobs),batch_semantics='all arms same CUDA batch; no historical/CPU rows paired',
                            frozen=phase=='evaluation',target_window=1000,checkpoint=str(base._checkpoint(controller)))
                        base._atomic_json(value,path)
                    print(json.dumps(dict(controller=controller,phase=phase,offset=offset,rows=len(jobs),cost=cost)),flush=True)
                finally:
                    for lane in lanes:lane.handoff.close()


if __name__=='__main__':main()
