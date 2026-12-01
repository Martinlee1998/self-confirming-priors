"""Offline independent D ledger: no rollout, model, scheduler or simulator imports."""
import argparse
from collections import Counter
import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np

T='ABCDE';ARMS=('N100','DTC100','N1000','DTC1000')
PRIORS=('P1','P2');STREAMS=(401,402);ACTORS=(*range(2026081911,2026081915),29001101,29001102)
def read(p):return json.loads(p.read_text('utf8'))
def prob(g,i,j):
    k=T.index(i)*5+T.index(j)
    return g['alpha'][k]/(g['alpha'][k]+g['beta'][k])
def support(g,m):
    missing=[t for t,b in zip(T,m) if not b]
    hard=[t for t in missing if not any(prob(g,s,t)>.5 for s in missing if s!=t)]
    if hard or not missing:return hard
    cost={t:sum(prob(g,s,t) for s in missing if s!=t) for t in missing}
    return [t for t in missing if math.isclose(cost[t],min(cost.values()),abs_tol=1e-12)]
def sig(g):
    return [support(g,b) for b in itertools.product((False,True),repeat=5) if not all(b)]
def active(g,source,target):return prob(g,source,target)>.5
def indexpick(eligible,u):
    q=1/len(eligible);r=0
    for v in eligible:
        r+=q
        if u<r:return v
    return eligible[-1]
def rng(world,stream,phase):
    k=11 if phase=='acq' else 21
    return [np.random.default_rng(np.random.SeedSequence([42300001,world,stream,key,20260827,13])).random(10001) for key in (k,k+1)]
def worldcheck(before,after,lane,arm,pr,phase,u):
    g=copy.deepcopy(before);H=lane['first_hit_steps'];n=lane['step_count'];ws=lane['windows']
    assert n==len(lane['actions'])==sum(w['actions'] for w in ws)==sum(lane['target_action_counts'].values())
    assert all(type(a)==int and 0<=a<17 for a in lane['actions']) and 0<n<=10_000
    hits=sorted((k for k in T if H[k] is not None),key=lambda k:(H[k],k))
    assert hits==lane['first_hit_order'] and all(1<=H[k]<=n for k in hits)
    assert lane['final_achievements']=={t:t in hits for t in T}
    assert lane['R']==next((i for i,t in enumerate(T) if t not in hits),5)/5
    b,t=('A','B') if pr=='P1' else ('B','C')
    disputed=[v=='A' and pr=='P2' for v in T]
    L=1000 if arm.endswith('1000') else 100;mutable=phase=='acq'
    dtc=mutable and arm.startswith('DTC')
    c=Counter(worlds=1,actions=n);c['ordered_b_before_t_worlds']=int(b in hits and t in hits and H[b]<H[t])
    c['at_start_wrong_active_worlds']=int(active(g,t,b))
    c['reached_disputed_mask_worlds']=int(pr=='P1' or ('A' in hits and all(v=='A' or H[v] is None or H[v]>H['A'] for v in T)))
    last=None;committed=0;end=0;spent=Counter();saved_updates=[]
    def commit(at,reason):
        nonlocal committed
        # Pending strict pairs become visible only at full-window, terminal, or final flush.
        h=0
        for a,z in itertools.permutations(hits,2):
            if H[a]<H[z] and committed<H[z]<=at:
                g['alpha'][T.index(a)*5+T.index(z)]+=1;g['beta'][T.index(z)*5+T.index(a)]+=1;h+=2
        committed=at;g['update_count']+=1
        saved_updates.append(dict(step=at,reason=reason,mutable=True,changed=bool(h),observations=h,update_count=g['update_count']))
    any_bottle=False;any_qualified=False;any_chall=False;any_target=False;any_both=False
    for w in ws:
        st=w['start_step'];assert st==end
        end=w['end_step'];length=end-st;target=w['target'];mask=[H[x] is not None and H[x]<=st for x in T]
        endmask=[H[x] is not None and H[x]<=end for x in T]
        assert w['start_mask']==mask and w['end_mask']==endmask and w['actions']==length and 0<length<=L
        choices=support(g,mask);assert w['ordinary_support']==choices and w['target_uniform']==u[st]
        missing=[x for x,b0 in zip(T,mask) if not b0]
        front=[z for z in missing if [s for s in missing if s!=z and active(g,s,z)]==[last]] if last else []
        assert w['preceding_qualifying_timeout']==last and w['frontier']==front
        is_ch=dtc and bool(front)
        expected=front[min(int(u[st]*len(front)),len(front)-1)] if is_ch else indexpick(choices,float(u[st]))
        assert target==expected and w['challenge']==is_ch,(pr,arm,st,expected,target)
        terminal=end==n and lane['stop_reason'] in ('E_HIT','TERMINAL')
        was_hit=H[target]==end;timeout=length==L and not was_hit and not terminal
        assert w['target_hit']==was_hit and w['timeout']==timeout
        assert end==n or was_hit or length==L
        qual=timeout and not is_ch and mask==endmask
        assert w['qualifying_ordinary_timeout']==qual
        if is_ch:
            c['challenge_windows']+=1;c['challenge_actions']+=length
        if mask==disputed and active(g,t,b):
            any_bottle=True;c['active_bottleneck_queries']+=1
            if last is None:c['bottleneck_queries_without_timeout_streak']+=1
            if not is_ch and target==t:
                c['bottleneck_ordinary_target_windows']+=1
                if length==L:c['bottleneck_full_length_windows']+=1
                if qual:c['bottleneck_qualifying_timeouts']+=1;any_qualified=True
            if last==t and b in front:c['bottleneck_live_next_queries_with_candidate']+=1
            if is_ch and target==b:
                any_chall=True;c['bottleneck_target_challenges']+=1
                if H[b] is not None and st<H[b]<=end:
                    any_target=True;c['b_hit_in_targeted_window']+=1
                    if H[t] is not None and H[b]<H[t]:
                        any_both=True;c['t_hit_later_same_world_after_in_window_b']+=1
        last=target if qual else None;spent[target]+=length
        if mutable and (length==L or terminal):commit(end,'terminal' if terminal else 'window')
    assert end==n and all(spent[t0]==lane['target_action_counts'][t0] for t0 in T)
    if mutable:
        commit(n,'world_end');g['first_hit_count']+=len(hits)
    assert saved_updates==lane['updates'] and g==after and lane['optimizer_steps']==0
    assert c['challenge_windows']==lane['challenges'] and c['challenge_actions']==lane['challenge_actions']
    c.update(bottleneck_queried_worlds=int(any_bottle),qualifying_bottleneck_worlds=int(any_qualified),
             challenged_bottleneck_worlds=int(any_chall),challenged_b_hit_worlds=int(any_target),
             challenged_b_then_t_worlds=int(any_both))
    return c

def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--actors',nargs='+',type=int,default=ACTORS);opt=ap.parse_args()
    assert all(a in ACTORS for a in opt.actors)
    grid={(v['stream'],v['phase']):v for v in read(opt.root/'bank.json')};allcells=[];total=Counter();cost=Counter()
    for actor in opt.actors:
        croot=opt.root/str(actor);assert read(croot/'complete.json')['physical']==2240
        frozen=read(croot/'frozen.json')
        for pr,s in itertools.product(PRIORS,STREAMS):
            b,t=('A','B') if pr=='P1' else ('B','C')
            init=None;prev=None;met={arm:Counter() for arm in ARMS};ys={arm:[] for arm in ARMS}
            for phase in ('acq','eval'):
                for entry in grid[s,phase]['eligible']:
                    w=entry['world'];row=read(croot/f'{pr}_{s}'/f'{phase}_{w}.json');tu,au=rng(w,s,phase)
                    assert row['identity']==[pr,actor,s,w] and row['phase']==phase
                    assert row['start_digest']==entry['digest'] and row['uniform_digests']==[hashlib.sha256(x.tobytes()).hexdigest() for x in (tu,au)]
                    if init is None:
                        init=row['before'];wrong=init[ARMS[0]];assert all(g==wrong for g in init.values())
                        assert prob(wrong,t,b)==.9 and prob(wrong,b,t)==.1
                    if prev is not None:assert prev==row['before']
                    if phase=='eval':assert row['before']==row['after']==frozen[f'{pr}_{s}']
                    for arm in ARMS:
                        lane=row['arms'][arm];counts=worldcheck(row['before'][arm],row['after'][arm],lane,arm,pr,phase,tu)
                        if phase=='acq':met[arm].update(counts)
                        else:ys[arm].append(lane['R'])
                        total[phase]+=1;cost[phase]+=lane['step_count']
                    prev=row['after']
            result={}
            gold=copy.deepcopy(init[ARMS[0]])
            for src,dst in [(t,b),(b,t)]:
                k=T.index(src)*5+T.index(dst);gold['alpha'][k],gold['beta'][k]=gold['beta'][k],gold['alpha'][k]
            for arm in ARMS:
                g=prev[arm];rm=not active(g,t,b);f=rm and active(g,b,t)
                result[arm]=dict(acquisition=dict(met[arm]),repaired='full' if f else 'partial' if rm else 'none',
                    wrong_score=prob(g,t,b),correct_score=prob(g,b,t),whole_provider_equal_oracle=sig(g)==sig(gold),
                    frozen_R=math.fsum(ys[arm])/len(ys[arm]),evaluation_worlds=len(ys[arm]))
            contrasts={}
            for L in (100,1000):
                dn,dw=f'N{L}',f'DTC{L}';delta=[x-y for x,y in zip(ys[dw],ys[dn])]
                contrasts[str(L)]=dict(delta_frozen_R=math.fsum(delta)/len(delta),
                       extra_total_actions=met[dw]['actions']-met[dn]['actions'],
                       gross_challenge_actions=met[dw]['challenge_actions'],
                       paired_map_wins=sum(x>0 for x in delta),paired_map_ties=delta.count(0),paired_map_losses=sum(x<0 for x in delta))
            allcells.append(dict(actor=actor,prior=pr,stream=s,arms=result,contrasts=contrasts))
    assert total=={'acq':len(opt.actors)*640,'eval':len(opt.actors)*1600}
    with opt.out.open('x',encoding='utf8') as handle:json.dump(dict(physical=dict(total),actions=dict(cost),cells=allcells),handle,indent=2,allow_nan=False)
    print(json.dumps({'passed':True,'physical':dict(total),'actors':opt.actors,'actions':dict(cost)}))

if __name__=='__main__':main()
