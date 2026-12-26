"""Replay the five observed divergent prefixes in all 32 positions."""
from pathlib import Path
import json
from collections import Counter
import argparse
import torch
import numpy as np
from fixed import d,m,setup,fixed_policy
import five

def test(panel,actor,phase,stream,seed,step):
    root=panel/str(actor)
    bank=m.read(root/'bank.json')
    prior='P2'
    item=next(b for b in bank[f'{prior}_{stream}'][phase] if b['world']==seed)
    raw=[m.read(root/f'{p}_{stream}/{phase}_{seed}.json') for p in ('P2','CD','DE')]
    raw=[(r,a,o) for r in raw for a,o in r['arms'].items() if o['step_count']>step]
    def key(o):
        return (tuple(o['actions'][:step]),tuple(tuple(q[:3]) for q in o['decisions'] if q[0]<=step))
    i,r0,a0,o0=next((idx,r,a,o) for idx,(r,a,o) in enumerate(raw)
                   if any(key(o)==key(v) and o['actions'][step]!=v['actions'][step] for _,_,v in raw))
    p=r0['identity'][0]
    lane=five.prepare(('full',actor,p,stream,phase,r0['ordinal'],item,a0,r0['before'][a0],r0['previous_history'][a0]))
    model,_=d.load_actor(actor)
    indices=list(range(32))
    hidden=model.initial_hidden(32,device='cuda')
    drift=[]
    for t in range(step+1):
        packet=lane.inputs()
        batch=m.stack([packet]*32)
        probs=fixed_policy(model,batch,hidden,indices)
        cdf=probs.cumsum(axis=1,dtype=np.float64)
        u=lane.uniforms[1][t]
        actions=np.minimum((cdf<=u).sum(1),16)
        if not np.array_equal(probs,np.broadcast_to(probs[0],probs.shape)):drift.append(t)
        if t==step:
            # Compare the same archived boundary even when all rows now agree.
            cut=min(v['actions'][step] for _,_,v in raw if key(v)==key(o0))
            print(json.dumps(dict(actor=actor,world=seed,phase=phase,stream=stream,step=step,target=lane.target,age=lane.age,first_probability_drift=drift[:1],
                action_counts=dict(Counter(map(int,actions))),boundary=cut,min_cdf=float(cdf[:,cut].min()),max_cdf=float(cdf[:,cut].max()),uniform=float(u),rows=actions.tolist())),flush=True)
            break
        chosen=o0['actions'][t]
        assert chosen in actions,(t,chosen,actions)
        lane.advance(cdf[int(np.where(actions==chosen)[0][0])])
        assert lane.actions[-1]==chosen
    lane.handoff.close()

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', type=Path, default=Path(__file__).resolve().parent / 'platform/formal/full')
    args = parser.parse_args()
    setup()
    m.CHALLENGE_ARMS=tuple(a for a in five.DEPTH+five.LEGACY+five.SELECTORS if a!='N')
    with torch.inference_mode():
        for x in [(11,'acq',302,33101003,15),(12,'eval',301,33100230,81),
                  (13,'eval',302,33101217,114),(14,'eval',301,33100300,30),
                  (14,'eval',302,33101202,20)]:
            test(args.panel,2026081900+x[0],*x[1:])
