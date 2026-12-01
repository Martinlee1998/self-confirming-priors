"""Replay fixed action sequences without an actor to audit timed endpoints and native state."""
import argparse,collections,gzip,json,sys
from pathlib import Path
import run as original

def check(root,panel):
    states={};n=steps=0;starts=collections.Counter()
    for file in sorted((root/panel).glob('*/*/complete.json')):
        with gzip.open(file.parent/'rows.jsonl.gz','rt')as f:
            for line in f:
                r=json.loads(line);seed=r['seed'];
                if panel=='timing'and (seed-42210000)%16:continue
                env=original.e.StableEnv(seed=seed);obs=env.reset();assert original.state_hash(env,obs)==r['reset_sha256'];assert states.setdefault(seed,r['reset_sha256'])==r['reset_sha256'];hits={};ret=0.;term=False
                for t,act in enumerate(r['actions'],1):
                    assert not term and r['target']not in hits
                    obs,reward,term,info=env.step(act);ret+=float(reward)
                    for k,v in info['achievements'].items():
                        if v and k not in hits:hits[k]=t
                assert hits==r['first_hits']and abs(ret-r['native_return'])<1e-6;target_t=hits.get(r['target'],1025);assert (target_t<=192)==r['target_hit_192']and (target_t<=1024)==r['target_hit_1024']
                if r['stop']=='target_hit':assert target_t==len(r['actions'])
                if r['stop']=='native_terminal':assert term
                if r['switch_after_step']is not None:assert hits[r['source']]==r['switch_after_step'] and r['arm']=='defer'
                n+=1;steps+=len(r['actions']);starts[r['actor']]+=1
    return {'panel':panel,'sampling':'all engineering rows or every 16th registered formal map across all actors/arms/pairs','physical_replays':n,'replayed_actions':steps,'new_policy_queries':0,'unique_maps':len(states),'by_actor':starts,'state_reward_hits_and_endpoints_match':True}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',choices=['smoke','timing']);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=check(Path(__file__).resolve().parent,a.panel)
    if a.panel=='smoke':assert r['physical_replays']==32
    else:assert r['physical_replays']==704
    with a.out.open('x')as f:json.dump(r,f,indent=2)
    print(r)
