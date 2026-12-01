"""Offline first differences in the full fixed-width E numerical control.

The original E reducer is retained unchanged. This copy changes its historical
nine-witness assertion to the prospectively required zero-witness criterion.
No model, simulator, provider, or row selection is used.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

KEYS=('reset_state_sha256','reset_rgb_sha256','primitive_uniform_sha256','decision_uniform_sha256')
ES=('projected','ES_paired'); N=('projected','N_paired'); FIX=('projected','fixed')
TW=('projected','type_witness'); PW=('persistent_soft','N_witness')
CONTRASTS=(('ES_minus_fixed',ES,FIX),('ES_minus_N',ES,N),('type_witness_minus_persistent_witness',TW,PW))

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def compact(r):
    act=bytes(r['actions']); hit=tuple(sorted(r['first_hit_steps'].items())); n=0; cmds=[]
    for q in r['decisions']:
        st,en=q['start_step'],q['end_step']; assert st==n and st<=en<=len(act); n=en
        mask=tuple(sorted(k for k,v in q['mask'].items() if v))
        assert mask==tuple(k for k,t in hit if t<=st)
        cmds.append((st,q['target'],mask,q['target_uniform']))
    assert n==len(act) and len(hit)==r['coverage']
    return dict(actions=act,commands=cmds,hits=hit,coverage=len(hit),cow=int('eat_cow' in dict(hit)),
                fingerprints=tuple(r[k] for k in KEYS), source=r['_source'],
                graph=(fingerprint(r['graph_start']),fingerprint(r['graph_end'])) if (r['initialization'],r['arm']) in (TW,PW) else None)

def commands_through(r,step):return [x for x in r['commands'] if x[0]<=step]
def hits_through(r,step):return [(name,t) for name,t in r['hits'] if t<=step]

def classify(l,r):
    assert l['fingerprints']==r['fingerprints']
    a,b=l['actions'],r['actions']; common=min(len(a),len(b))
    i=next((j for j,(v,w) in enumerate(zip(a,b)) if v!=w),None)
    if i is None and len(a)==len(b):
        exact=l['commands']==r['commands'] and l['hits']==r['hits']
        return ('identical_actions_requests_and_first_hits' if exact else 'identical_actions_different_requests_or_first_hits'),None
    length_only=i is None; idx=common if length_only else i
    # An action at zero-indexed idx is taken after idx prior primitives. First-hit times are one-based.
    lc,rc=commands_through(l,idx),commands_through(r,idx)
    lu,ru=[(c[0],c[1]) for c in lc],[(c[0],c[1]) for c in rc]
    lh,rh=hits_through(l,idx),hits_through(r,idx)
    same_request=(lu==ru); same_recorded=lc==rc and lh==rh
    if length_only:
        label='length_only_after_matching_recorded_prefix' if same_recorded else 'length_only_after_different_requests_or_recorded_state'
    elif not same_request:
        # An unequal request at this same decision instant is upstream of the action drawn at idx.
        past_l=[v for v in lu if v[0]<idx];past_r=[v for v in ru if v[0]<idx]
        label='different_request_before_first_different_action' if past_l!=past_r else 'different_request_at_first_different_action'
    elif not same_recorded:
        label='different_recorded_mask_hits_or_draw_before_action_with_matching_requests'
    else:
        label='different_action_with_matching_recorded_requests_ages_masks_hits_and_draws'
    def at(c):
        if not c:return None
        st,tar,mask,uniform=c[-1]
        return dict(start=st,target=tar,age_steps=idx-st,normalized_age=min(1000,idx-st)/1000,
                    achieved_mask=list(mask),target_uniform=uniform)
    def request(c):return [dict(start=x[0],target=x[1],achieved_mask=list(x[2]),target_uniform=x[3]) for x in c]
    return label,dict(first_action_index_zero_based=idx,earlier_primitive_count=idx,
            left_action=None if idx>=len(a) else a[idx],right_action=None if idx>=len(b) else b[idx],
            left_command=at(lc),right_command=at(rc),left_issued_history=request(lc),right_issued_history=request(rc),
            recorded_first_hits_prior_left=lh,recorded_first_hits_prior_right=rh,
            all_issued_starts_targets_through_action_equal=same_request,
            prior_online_record_equal=same_recorded,earlier_primitive_prefix_sha256=hashlib.sha256(a[:idx]).hexdigest())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('formal',type=Path);ap.add_argument('verified',type=Path);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    pending=defaultdict(dict)
    for f in sorted(args.formal.glob('*/*.jsonl.gz')):
        with gzip.open(f,'rt',encoding='utf8') as h:
            for n,line in enumerate(h,1):
                r=json.loads(line);phase=r['phase']; arm=(r['initialization'],r['arm'])
                assert phase in ('acquisition','frozen') and arm in (ES,N,FIX,TW,PW)
                key=(phase,r['fit'],r['proposal'],r['stream'],r['seed']); assert arm not in pending[key]
                r['_source']=[f.relative_to(args.formal).as_posix(),n];pending[key][arm]=compact(r)
    categories=defaultdict(lambda:defaultdict(Counter));witness=[]
    for key,arms in sorted(pending.items()):
        phase,fit,proposal,stream,seed=key
        assert set(arms)==({ES,N,TW,PW} if phase=='acquisition' else {ES,N,FIX,TW,PW})
        for name,left,right in CONTRASTS:
            if right not in arms:continue
            l,r=arms[left],arms[right];category,details=classify(l,r);counts=categories[phase,name][category]
            counts.update(pairs=1,left_coverage=l['coverage'],right_coverage=r['coverage'],
                          delta_coverage=l['coverage']-r['coverage'],left_cow=l['cow'],right_cow=r['cow'],delta_cow=l['cow']-r['cow'])
            if left==TW:
                assert l['graph']==r['graph']
                if category!='identical_actions_requests_and_first_hits':
                    assert phase=='frozen' and details is not None
                    witness.append(dict(fit=fit,proposal=proposal,stream=stream,map=seed,left_record=l['source'],right_record=r['source'],
                        left_coverage=l['coverage'],right_coverage=r['coverage'],left_cow=l['cow'],right_cow=r['cow'],
                        paired_fingerprints=dict(zip(KEYS,l['fingerprints'])),numeric_start_end_graph_sha256=l['graph'],
                        category=category,**details))
    verified=json.loads(args.verified.read_text('utf8'));get=lambda ref: next(s for s in verified['summaries'] if s['key']==ref)
    summ=[]
    for (phase,name),cats in sorted(categories.items()):
        totals=Counter();[totals.update(x) for x in cats.values()]
        denom=totals['pairs'];assert denom==(1152 if phase=='acquisition' else 2304)
        if phase=='frozen':
            expected=(get(['projected','ES_paired',64,'projected_fixed']) if name=='ES_minus_fixed' else
                      get(['projected','ES_paired',64,'projected_N_same_budget']) if name=='ES_minus_N' else {'delta_coverage':0,'delta_cow_rate':0})
            assert abs(totals['delta_coverage']/denom-expected['delta_coverage'])<1e-12
            assert abs(totals['delta_cow']/denom-expected['delta_cow_rate'])<1e-12
        summ.append(dict(phase=phase,contrast=name,totals=totals,categories=dict(cats)))
    assert not witness, 'The equivalent witness arms must match after numerical coupling control.'
    obj=dict(purpose='Post hoc first-divergence audit; no rows excluded and no simulations or inference executed.',
             conventions='Actions are zero-indexed, first hits one-indexed. Age resets at every issued command; complete command starts determine the whole age history. Tests only recorded inputs: per-primitive RGB, per-step logits and batch layouts were not archived.',
             denominator='The three frozen comparisons reuse the same 2304 map/fit/proposal keys. Acquisition checks share 1152 keys and are distinct from frozen endpoints.',
             coverage_unit='delta_coverage sums left minus right achievement counts; divide by all paired worlds for the contribution to the registered mean. delta_cow is likewise a count.',
             results=summ,unmatched_frozen_witness_pairs=witness,
             equivalent_witness_arms_match=True,execution='fixed-width original-grid numerical control')
    with args.out.open('x',encoding='utf8') as h:json.dump(obj,h,indent=2,allow_nan=False)
    for row in summ:
        print(row['phase'],row['contrast'],[(k,v['pairs'],v['delta_coverage'],v['delta_cow']) for k,v in row['categories'].items()])

if __name__=='__main__':main()
