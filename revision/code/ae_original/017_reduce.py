"""Independent standard-library check of A, with no controller execution."""
import argparse
from collections import Counter
from copy import deepcopy
import gzip
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean

TARGETS = (
    'collect_coal','collect_diamond','collect_drink','collect_iron','collect_sapling','collect_stone','collect_wood',
    'defeat_skeleton','defeat_zombie','eat_cow','eat_plant','make_iron_pickaxe','make_iron_sword','make_stone_pickaxe',
    'make_stone_sword','make_wood_pickaxe','make_wood_sword','place_furnace','place_plant','place_stone','place_table',
    'wake_up')
IDX={t:i for i,t in enumerate(TARGETS)}
N=len(TARGETS)


def load(p):
    return json.loads(p.read_text(encoding='utf8'))


def frames(p):
    with gzip.open(p,'rt',encoding='utf8') as f:
        yield from (json.loads(s) for s in f)


def edge(a,b):
    return IDX[a]*N+IDX[b]


def probabilities(alpha,beta):
    return [a/(a+b) for a,b in zip(alpha,beta)]


def support(p,missing):
    good=[b for b in missing if not any(p[a*N+b]>.5 for a in missing if a!=b)]
    if good:
        return good
    penalties=[sum(p[a*N+b] for a in missing if a!=b) for b in missing]
    return [b for b,k in zip(missing,penalties) if math.isclose(k,min(penalties),abs_tol=1e-12)]


def ordinary(good,u):
    cumulative=0.
    for idx in good:
        cumulative+=1./len(good)
        if u<cumulative:
            return idx
    return good[-1]


def same_candidate(x,y):
    if x is None or y is None:
        return x==y
    # Scalar arithmetic and NumPy-backed sources can differ by a few ULPs.
    return ({k:v for k,v in x.items() if k!='decision_impact'}==
            {k:v for k,v in y.items() if k!='decision_impact'}
            and math.isclose(x['decision_impact'],y['decision_impact'],rel_tol=0.,abs_tol=1e-14))


def check_row(r,graph,h0,soft):
    n=r['native_steps']
    start=r['graph_start']
    end=r['graph_end']
    decisions=r['decisions']
    hits=r['first_hit_steps']
    arm=r['arm']
    gated=r['initialization']=='persistent_soft'
    train=r['phase']=='acquisition'
    mode=arm.split('_')[0] if train else 'N'
    assert r['coverage']==len(hits)
    assert r['cow_without_sword']==('eat_cow' in hits and 'make_iron_sword' not in hits)
    assert r['cow_before_sword']==('eat_cow' in hits and 'make_iron_sword' in hits and
                                   hits['eat_cow']<hits['make_iron_sword'])
    assert start==graph
    assert 0<n==len(r['actions'])<=1024 and all(type(i) is int and 0<=i<17 for i in r['actions'])
    assert 0<len(decisions)<=24 and r['decisions'][-1]['end_step']==n
    assert all(x in IDX and 1<=step<=n for x,step in hits.items())
    A,B=start['alpha'][:],start['beta'][:]
    p=probabilities(A,B)
    first_p=p[:]
    soft_ids={edge(a,b) for a,b in soft}
    pair_counts=sorted((y_step,edge(x,y),edge(y,x)) for x,x_step in hits.items()
                       for y,y_step in hits.items() if x_step<y_step)
    pending=iter(pair_counts)
    next_pair=next(pending,None)
    commits=r['paired_commits']
    cursor=0
    history=deepcopy(h0)
    used=set()
    used_masks=set()
    challenges=[]

    def apply_commit(obj):
        nonlocal next_pair,p
        total=0
        while next_pair is not None and next_pair[0]<=obj['step']:
            _,x,y=next_pair
            A[x]+=1.
            B[y]+=1.
            total+=2
            next_pair=next(pending,None)
        assert total==obj['observations']
        p=probabilities(A,B)

    for j,d in enumerate(decisions):
        at=d['start_step']
        assert at==(decisions[j-1]['end_step'] if j else 0)
        assert 0<d['end_step']-at<=192
        assert d['target_hit']==(hits.get(d['target'])==d['end_step'])
        assert d['mask']=={t:t in hits and hits[t]<=at for t in TARGETS}
        while cursor<len(commits) and commits[cursor]['step']<=at:
            apply_commit(commits[cursor])
            cursor+=1
        effective=p[:] if gated else p
        if gated:
            for q in soft_ids:
                effective[q]=.01
        missing=[IDX[t] for t in TARGETS if not d['mask'][t]]
        assert missing
        good=support(effective,missing)
        assert d['ordinary_support']==[TARGETS[i] for i in good]
        u=d['target_uniform']
        assert 0<=u<1
        actual=d['probe']
        candidates=[]
        if mode=='type' and len(used)<2:
            for b in missing:
                if TARGETS[b] in used:
                    continue
                blockers=[a for a in missing if a!=b and p[a*N+b]>.5]
                if blockers and all(a*N+b in soft_ids for a in blockers):
                    candidates.append(dict(probe_target=TARGETS[b],blockers=[TARGETS[a] for a in blockers],rule='unanimous_soft'))
            assert candidates==d['candidates'], ('type candidate trace',r['seed'],arm,j,candidates,d['candidates'])
            expected=candidates[int(u*len(candidates))] if candidates else None
            assert expected==actual
            if actual:
                used.add(actual['probe_target'])
        elif mode=='ES':
            mask=''.join('1' if d['mask'][x] else '0' for x in TARGETS)
            if len(used)<3 and mask not in used_masks:
                for b in missing:
                    blocker=[a for a in missing if a!=b and p[a*N+b]>.5]
                    if len(blocker)!=1 or blocker[0] not in good:
                        continue
                    a0=blocker[0]
                    x,y=TARGETS[b],TARGETS[a0]
                    k='|'.join(sorted((x,y)))
                    hist=history.get(k,{})
                    if k in used or hist.get('retired') or hist.get('cooldown_until_world',0)>=r['ordinal']:
                        continue
                    cf=p[:]
                    cf[a0*N+b]=.1
                    other=support(cf,missing)
                    impact=.5*sum(abs((1/len(good) if k in good else 0.)-
                                        (1/len(other) if k in other else 0.)) for k in range(N))
                    candidates.append(dict(pair=[x,y],pair_key=k,mask=mask,probe_target=x,blocker=y,
                                           evidence_edge=[x,y],evidence_edge_probability_before=p[b*N+a0],
                                           decision_impact=impact))
            assert len(candidates)==len(d['candidates']) and all(same_candidate(x,y) for x,y in zip(candidates,d['candidates'])), (
                'ES candidate trace',r['seed'],arm,j,candidates,d['candidates'])
            if candidates:
                top=max(c['decision_impact'] for c in candidates)
                tied=sorted((c for c in candidates if math.isclose(c['decision_impact'],top,abs_tol=1e-12)),
                            key=lambda c:c['pair_key'])
                assert same_candidate(actual,tied[int(u*len(tied))])
                used.add(actual['pair_key'])
                used_masks.add(mask)
                challenges.append(actual)
            else:assert actual is None
        else:
            assert not d['candidates'] and actual is None
        assert d['target']==(actual['probe_target'] if actual else TARGETS[ordinary(good,u)])
    if train:
        assert commits and commits[-1]['step']==n and commits[-1]['trigger']=='terminal'
        for c in commits[cursor:]:apply_commit(c)
        assert next_pair is None
        expected_w={(a,b) for a in TARGETS for b in hits if a not in hits and first_p[edge(a,b)]>.5}
        recorded={tuple(x['edge']):x for x in r['witnesses']}
        assert set(recorded)==expected_w and len(recorded)==len(r['witnesses'])
        for (a,b),obj in recorded.items():
            q=edge(a,b)
            assert obj['p_start']==first_p[q] and obj['p_after_paired']==A[q]/(A[q]+B[q])
            assert obj['beta_added']==int(arm.endswith('_witness'))
            B[q]+=obj['beta_added']
            assert obj['p_final']==A[q]/(A[q]+B[q])
        assert start['update_count']+len(commits)==end['update_count']
        assert start['first_hit_count']+len(hits)==end['first_hit_count']
        assert A==end['alpha'] and B==end['beta']
        assert not any(end['pending_positive']) and not any(end['pending_counter'])
        assert len(challenges)==len(r['ES_pair_credits'])
        for c,d in zip(challenges,r['ES_pair_credits']):
            a,b=c['pair']
            any_hit=a in hits or b in hits
            both=a in hits and b in hits and hits[a]<hits[b]
            p_after=probabilities(A,B)[edge(a,b)]
            crossed=c['evidence_edge_probability_before']<.5<=p_after
            assert (d['first_hit'],d['discriminating'],d['crosses'],d['evidence_edge_after'])==(any_hit,both,crossed,p_after)
            h=history.setdefault(c['pair_key'],dict(pair=[a,b],attempts=0,first_hit_yield=0,discriminating_yield=0,
                consecutive_zero_yield=0,cooldown_until_world=0,retired=False))
            h['attempts']+=1;h['first_hit_yield']+=any_hit;h['discriminating_yield']+=both
            h['consecutive_zero_yield']=0 if both else h['consecutive_zero_yield']+1
            if h['consecutive_zero_yield']>=3:
                h['consecutive_zero_yield']=0;h['cooldown_until_world']=r['ordinal']+3
            if both and crossed and r['ES_signature_movement']['moved']:
                h['retired']=True
            assert h==d['record_after']
    else:
        assert not commits and not r['witnesses'] and not r['ES_pair_credits'] and start==end
    assert r['ES_history']==history
    p1=probabilities(end['alpha'],end['beta'])
    s0=sorted([list((a,b)) for a,b in soft if first_p[edge(a,b)]>.5])
    s1=sorted([list((a,b)) for a,b in soft if p1[edge(a,b)]>.5])
    assert r['numeric_active_soft_start']==s0 and r['numeric_active_soft_end']==s1
    assert r['enabled_soft_end']==([] if gated else s1)
    assert r['newly_numeric_active_soft']==[x for x in s1 if x not in s0]
    assert r['gated_witness_beta_added']==sum(w['beta_added'] for w in r['witnesses'] if gated and tuple(w['edge']) in soft)


def initial(data,projected,soft):
    d={(r['from_achievement'],r['to_achievement']):r['prior_probability'] for r in data['edge_priors']}
    p=[.01 if projected and (a,b) in soft else d.get((a,b),.01) for a,b in product(TARGETS,repeat=2)]
    return dict(arm='U',alpha=[10*x for x in p],beta=[10*(1-x) for x in p],
                pending_positive=[0.]*N**2,pending_counter=[0.]*N**2,update_count=0,first_hit_count=0)


def compare(x,y):
    assert x.keys()==y.keys()
    d=[x[k][0]-y[k][0] for k in x]
    return dict(coverage_difference=fmean(d),cow_hit_rate_difference=fmean(x[k][1]-y[k][1] for k in x),
        gains=sum(z>0 for z in d),ties=sum(z==0 for z in d),losses=sum(z<0 for z in d))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('formal',type=Path)
    ap.add_argument('--cohort',type=Path,required=True,help='Directory of six original parsed JSON files')
    ap.add_argument('--lock',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    lock=load(a.lock)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(a.lock)==load(a.formal/'contract.json')['lock_sha256']
    assert all(sha(a.cohort/f'{k}.json')==v for k,v in load(a.formal/'contract.json')['fixed_proposals_sha256'].items())
    p={s:load(a.cohort/f'{s}.json') for s in lock['fixed_proposal_slots']}
    soft={s:{(r['from_achievement'],r['to_achievement']) for r in d['edge_priors'] if r['edge_type']=='soft_facilitator'}
          for s,d in p.items()}
    configs=lock['arms']
    streams={s['id']:s for s in lock['streams']}
    keys=[(s,k,init,arm) for s in p for k in streams for init,arms in configs.items() for arm in arms]
    by_phase=Counter()
    common={}
    acq_stats={}
    eval_stats={}
    comparisons=[]
    for fit in lock['fits']:
        folder=a.formal/str(fit)
        start={k:initial(p[k[0]],k[2]!='raw',soft[k[0]]) for k in keys}
        state=start.copy()
        hist={k:{} for k in keys}
        snapshots={}
        seen=set()
        acq_current={k:Counter() for k in keys}
        def audit(r,depth=None):
            s,stream,init,arm=(r[k] for k in ('proposal','stream','initialization','arm'))
            k=s,stream,init,arm
            assert k in start and r['fit']==fit
            assert r['phase']==('acquisition' if depth is None else 'frozen')
            identity=(k,depth,r['seed'])
            assert identity not in seen
            seen.add(identity)
            x=(r['reset_state_sha256'],r['reset_rgb_sha256'],r['primitive_uniform_sha256'],r['decision_uniform_sha256'])
            ck=stream,r['seed']
            assert common.setdefault(ck,x)==x
            g=state[k] if depth is None else start[k] if depth==0 else snapshots[depth][k]
            check_row(r,g,hist[k] if depth is None else {},soft[s])
            by_phase[r['phase']]+=1
            by_phase['actions']+=r['native_steps']
            return k
        for ordinal in range(1,lock['acquisition_worlds']+1):
            rr=list(frames(folder/f'acq_{ordinal:03d}.jsonl.gz'))
            assert len(rr)==sum(k[3]!='fixed' for k in keys)
            for r in rr:
                assert r['seed']==streams[r['stream']]['acquisition_first']+ordinal-1 and r['ordinal']==ordinal
                k=audit(r)
                assert k[3]!='fixed'
                state[k]=r['graph_end'];hist[k]=r['ES_history']
                c=acq_current[k]
                c.update(worlds=1,actions=r['native_steps'],selection_decisions=len(r['decisions']),
                         probes=sum(d['probe'] is not None for d in r['decisions']),
                         cow_hits=int('eat_cow' in r['first_hit_steps']),
                         witness_increments=sum(w['beta_added'] for w in r['witnesses']),
                         witness_updates_on_gated_pairs=r['gated_witness_beta_added'],
                         numeric_reopenings=len(r['newly_numeric_active_soft']))
            if ordinal in lock['snapshots']:
                snapshots[ordinal]=state.copy()
                assert load(folder/f'snapshot_{ordinal:02d}.json')=={':'.join(map(str,k)):g for k,g in state.items()}
                for k,c in acq_current.items():
                    if k[3]!='fixed':
                        acq_stats[(fit,*k,ordinal)]=dict(c)
        maps={}
        for f in sorted(folder.glob('eval_*.jsonl.gz')):
            for r in frames(f):
                dep=r['snapshot_depth']
                k=audit(r,dep)
                assert (dep==0 and k[3]=='fixed') or (dep in lock['snapshots'] and k[3]!='fixed')
                n=r['seed']-streams[r['stream']]['evaluation_first']
                assert 0<=n<lock['evaluation_worlds'] and n+1==r['ordinal']
                maps.setdefault((k,dep),{})[r['seed']] = (r['coverage'],int('eat_cow' in r['first_hit_steps']),
                    r['native_steps'],r['native_return'],len(r['numeric_active_soft_end']),len(r['enabled_soft_end']))
        for k in keys:
            for dep in ((0,) if k[3]=='fixed' else lock['snapshots']):
                vals=maps[k,dep]
                assert len(vals)==lock['evaluation_worlds']
                names='coverage cow_hit actions native_return numeric_active_soft enabled_active_soft'.split()
                eval_stats[(fit,*k,dep)]={n:fmean(v[j] for v in vals.values()) for j,n in enumerate(names)}
                if k[3]!='fixed':
                    init=k[2] if k[2]!='persistent_soft' else 'projected'
                    fixed=maps[(k[0],k[1],init,'fixed'),0]
                    comparisons.append(dict(fit=fit,proposal=k[0],stream=k[1],initialization=k[2],
                                            arm=k[3],depth=dep,**compare(vals,fixed)))
    final=load(a.formal/'complete.json')
    assert by_phase['acquisition']==final['acquisition']==lock['physical_episodes']['acquisition']
    assert by_phase['frozen']==final['evaluation']==lock['physical_episodes']['evaluation']
    assert by_phase['actions']==final['actions'] and len(common)==final['matched_world_keys']
    primary=[r for r in comparisons if r['initialization']=='projected' and r['arm']=='ES_paired' and r['depth']==64]
    assert len(primary)==24
    as_table=lambda d:[dict(zip(('fit','proposal','stream','initialization','arm','depth'),k),**v)
                       for k,v in sorted(d.items())]
    result=dict(verified=True,counts=dict(by_phase),unique_common_native_maps=len(common),primary_cells=primary,
                primary_equal_weight_mean=fmean(r['coverage_difference'] for r in primary),
                paired_vs_corresponding_fixed=comparisons,acquisition_costs=as_table(acq_stats),
                frozen_endpoints=as_table(eval_stats),unused_fixed_duplicates=0)
    with a.out.open('x',encoding='utf8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(dict(verified=True,counts=dict(by_phase),cells=len(primary),
                          primary_equal_weight_mean=result['primary_equal_weight_mean'])))


if __name__=='__main__':
    main()
