"""Matched forced request timing; fixed public neural policies or the privileged script."""
import argparse, collections, gzip, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent;CAP=HERE.parent/'capacity';sys.path.insert(0,str(CAP))
from teacher import R2,FOCUS,TARGETS,Full22,NativeReadOnlyView,write_json
import eval_selector22 as e

PAIRS=(('collect_wood','place_table'),('place_table','make_wood_pickaxe'),('make_wood_pickaxe','collect_stone'),('collect_stone','place_stone'))
H=1024

def checkpoint(actor,stage):
    if actor=='script':return None
    kind,seed=actor.split('_');seed=int(seed)
    path=R2/f'controller_{seed}/checkpoint.pt' if kind=='legacy' else CAP/f'{kind}_{seed}/checkpoint_{stage}.pt'
    data=torch.load(path,map_location='cpu',weights_only=False);assert data['seed']==seed and data['completed_updates']==stage and tuple(data['target_order'])==TARGETS
    model=e.make_model().cuda().eval();model.load_state_dict(data['model']);return model

def state_hash(env,obs):
    q=env._player;d={'world':e.reset_fingerprint(env,obs),'pos':list(map(int,q.pos)),'facing':list(map(int,q.facing)),'inventory':{k:int(v)for k,v in q.inventory.items()},'achievements':{k:int(v)for k,v in q.achievements.items()}}
    return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()

class Trial:
    def __init__(self,spec):
        self.seed,self.source,self.target,self.arm=spec;self.env=e.StableEnv(seed=self.seed);self.obs=self.env.reset();self.reset=state_hash(self.env,self.obs)
        assert not any(self.env._player.achievements.values());self.cap=e.PublicCapture();self.au=e.uniform_sequence(self.seed,0,1,H);self.hit={};self.actions=[];self.stop=None;self.switch=None;self.cmd=self.source if self.arm=='defer' else self.target;self.age=0;self.ret=0.;self.replans=[]
    def actor_input(self):return self.cap.capture(self.env,self.obs,self.cmd,self.age)
    def step(self,a):
        assert self.stop is None;rec=self.env.step(int(a));self.obs=rec[0];self.cap.prev=int(a);self.actions.append(int(a));t=len(self.actions);self.age+=1;self.ret+=float(rec[1]);fresh=[k for k,v in rec[3]['achievements'].items()if v and k not in self.hit];self.hit.update({k:t for k in fresh})
        if self.target in self.hit:self.stop='target_hit'
        elif rec[2]:self.stop='native_terminal'
        elif t==H:self.stop='action_cap'
        elif self.arm=='defer' and self.switch is None and self.source in self.hit:self.switch=t;self.cmd=self.target;self.age=0
        return rec
    def result(self):
        assert self.stop and len(self.actions)<=H
        prior=None if self.source is None or self.target not in self.hit else self.source in self.hit and self.hit[self.source]<self.hit[self.target]
        return {'seed':self.seed,'source':self.source,'target':self.target,'arm':self.arm,'reset_sha256':self.reset,'action_uniform_sha256':e.digest(self.au),'actions':self.actions,'first_hits':self.hit,'source_before_target_when_target_hit':prior,'target_hit_192':self.hit.get(self.target,H+1)<=192,'target_hit_1024':self.target in self.hit,'switch_after_step':self.switch,'stop':self.stop,'native_return':self.ret,'script_replans':self.replans}

def neural(model,specs):
    ep=[Trial(sp) for sp in specs];rs=[x.actor_input()for x in ep];hidden=model.initial_hidden(len(ep),device='cuda')
    with torch.inference_mode():
        while not all(x.stop for x in ep):
            b={k:torch.from_numpy(np.stack([r[k]for r in rs])[None]).cuda()for k in rs[0]};output=e.policy_forward(model,b,hidden);hidden=output['final_hidden'];p=output['policy_logits'][0].float().softmax(-1).cpu().numpy();actions=e.inverse_cdf(p,[x.au[min(len(x.actions),H-1)]for x in ep]);
            for i,x in enumerate(ep):
                if x.stop:continue
                x.step(actions[i]);
                if not x.stop:rs[i]=x.actor_input()
    return [x.result()for x in ep]

class ControlTransition(Exception):pass

def script(spec):
    x=Trial(spec)
    while not x.stop:
        start=len(x.actions);cmd=x.cmd
        def callback(a):
            ret=x.step(a)
            if x.stop or x.cmd!=cmd:raise ControlTransition()
            return ret
        ctrl=Full22(NativeReadOnlyView(x.env),callback,horizon=H-start)
        try:
            ret=ctrl.execute(cmd)
            if not x.stop and len(x.actions)==start:x.stop='script_no_progress'
            x.replans.append({'start':start,'end':len(x.actions),'target':cmd,'reason':ret.get('failure') or 'planner_return'})
        except ControlTransition:
            x.replans.append({'start':start,'end':len(x.actions),'target':cmd,'reason':x.stop or 'actual_prerequisite_hit'})
    return x.result()

def main():
    p=argparse.ArgumentParser();p.add_argument('panel',choices=['dev','timing','smoke']);p.add_argument('actor');p.add_argument('--stage',type=int,default=20000);p.add_argument('--batch',type=int,default=32);p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=1);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    model=checkpoint(a.actor,a.stage);assert a.batch%2==0 and 0<=a.part<a.parts
    out=HERE/a.panel/f'{a.actor}_{a.stage}'/f'part_{a.part}_of_{a.parts}';out.mkdir(parents=True,exist_ok=False)
    T=time.monotonic();n=0;counts=collections.Counter();actions=0
    if a.panel=='dev': groups=[[(s,None,t,'direct')for s in range(42120000,42120064) if (s-42120000)%a.parts==a.part]for t in FOCUS]
    else:
        base,num=(42008048,2) if a.panel=='smoke' else (42210000,128)
        groups=[[(s,source,target,arm)for s in range(base,base+num) if (s-base)%a.parts==a.part for arm in ('now','defer')]for source,target in PAIRS]
    with gzip.open(out/'rows.jsonl.gz','xt',compresslevel=3)as f:
        for group in groups:
            for i in range(0,len(group),a.batch):
                specs=group[i:i+a.batch];rs=neural(model,specs) if model is not None else [script(sp)for sp in specs]
                if a.panel!='dev':
                    for x,y in zip(rs[::2],rs[1::2]):assert (x['seed'],x['reset_sha256'],x['action_uniform_sha256'])==(y['seed'],y['reset_sha256'],y['action_uniform_sha256'])
                for r in rs:f.write(json.dumps(dict(r,actor=a.actor,stage=a.stage),separators=(',',':'))+'\n');n+=1;actions+=len(r['actions']);counts[r['stop']]+=1
            f.flush();print('completed target',group[0][2],'rows',n,'seconds',round(time.monotonic()-T),flush=True)
    write_json(out/'complete.json',{'panel':a.panel,'actor':a.actor,'stage':a.stage,'part':a.part,'parts':a.parts,'rows':n,'actions':actions,'stops':counts,'seconds':time.monotonic()-T})

if __name__=='__main__':main()
