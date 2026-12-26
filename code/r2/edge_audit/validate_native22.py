"""Independent read-only replay of matched B20 follow-up graphs and decisions."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product, permutations
import json
import math
import os
from pathlib import Path
from statistics import mean

for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
import numpy as np

from b20_reduce import episode, grouped, paired_ci, REPO
from witness_audit import SOURCE, OUT, ACTORS, B, B_EVAL, TS, I, RULES, ST, emit, rows, read, active

R = Path(os.environ.get('B20_NATIVE22',SOURCE.parents[2]/'outputs/r2/native22'))
N, ES = RULES
G = 'G_paired'
INC = {(t,'place_stone') for t in ('collect_wood','place_table','make_wood_pickaxe','collect_stone')}
keys = ('reset_rgb_sha256','reset_state_sha256','primitive_uniform_sha256','decision_uniform_sha256')


def load(p):
    return json.loads(read(p))


def project(base):
    source=load(REPO/'revision/final/llm/responses/N20_six/pro_2.json')
    proposals=json.loads(source['content'])['edge_priors']
    edges={(e['from_achievement'],e['to_achievement']):e for e in proposals}
    assert len(edges)==len(proposals)
    soft=deepcopy(base)
    changes=[]
    for i,(a,b) in enumerate(product(TS,repeat=2)):
        e=edges.get((a,b),{})
        p=e.get('prior_probability',.01)
        assert base['alpha'][i]==10*p and base['beta'][i]==10*(1-p)
        if e.get('edge_type')=='soft_facilitator':
            changes.append(dict(source=a,target=b,raw=p,projected=.01,deactivated=p>.5))
            soft['alpha'][i]=.1
            soft['beta'][i]=9.9
    return soft,changes


def edit(g,base,edges,insert=False):
    new=deepcopy(g)
    for x,y in edges:
        i=I[x]*22+I[y]
        new['alpha'][i],new['beta'][i]=(9.,1.) if insert else (base['alpha'][i],base['beta'][i])
    return new


def inverse(opts,u):
    c=0.
    for t in opts:
        c+=1/len(opts)
        if u<c:
            return t
    return opts[-1]


def uniforms(r):
    values=np.random.default_rng(np.random.SeedSequence([r['seed'],r['stream'],0,41101999])).random(24)
    assert all(d['target_uniform']==values[j] for j,d in enumerate(r['decisions']))


def choices(graph,mask):
    edges=active(graph)
    left=[t for t in TS if not mask[t]]
    unmet={y:{x for x in left if (x,y) in edges} for y in left}
    support=[t for t in left if not unmet[t]]
    assert support, 'Unexpected fallback: verify numerical tie-breaking separately.'
    return support,unmet


def check_s(r,counts):
    for d in r['decisions']:
        support,unmet=choices(r['graph_start'],d['mask'])
        assert not d['probe'] and not d['candidates'] and not d['fallback']
        assert support==d['ordinary_support']
        gain={x:sum(not (unmet[y]-{x}) for y in unmet if y not in support) for x in support}
        choices_s=[x for x in support if gain[x]==max(gain.values())]
        assert d['eligible_max']==choices_s and gain==d['new_unlocks']
        assert d['target']==inverse(choices_s,d['target_uniform'])
        counts['s_decisions']+=1
        counts['s_narrowed']+=choices_s!=support
        counts['s_target_changed_at_local_mask']+=d['target']!=inverse(support,d['target_uniform'])


def check_g(r,history,counts):
    hits=r['first_hit_steps']
    g=deepcopy(r['graph_start'])
    last=0
    used_masks,used_pairs=set(),set()
    pending=iter(r['paired_commits'])
    marker=next(pending,None)
    def commit(k):
        nonlocal last,marker
        while marker and marker['step']<=k:
            stop=marker['step']
            observations=0
            for a,b in permutations(hits,2):
                if hits[a]<hits[b] and last<hits[b]<=stop:
                    g['alpha'][I[a]*22+I[b]]+=1
                    g['beta'][I[b]*22+I[a]]+=1
                    observations+=2
            assert marker['observations']==observations
            last=stop
            marker=next(pending,None)
    u_count=Counter()
    for j,d in enumerate(r['decisions']):
        assert d['mask']=={t:hits.get(t,1025)<=d['start_step'] for t in TS}
        commit(d['start_step'])
        support,unmet=choices(g,d['mask'])
        assert d['ordinary_support']==support
        mask=''.join(str(int(d['mask'][t])) for t in TS)
        expected={}
        if j>0 and len(used_pairs)<3 and mask not in used_masks:
            for y,parents in unmet.items():
                if len(parents)!=1: continue
                x=next(iter(parents))
                if x not in support: continue
                key='|'.join(sorted((x,y)))
                prior=history.get(key,{})
                if (key not in used_pairs and not prior.get('retired')
                    and prior.get('cooldown_until_world',0)<r['ordinal']):
                    expected[key]=(y,x)
        assert [d0['pair_key'] for d0 in d['candidates']]==list(expected)
        for c in d['candidates']:
            y,x=expected[c['pair_key']]
            assert (c['probe_target'],c['blocker'])==(y,x) and c['mask']==mask
            # Removing the sole active predecessor adds exactly one member.
            assert math.isclose(c['decision_impact'],1/(1+len(support)),abs_tol=1e-12)
        u=d['target_uniform']
        counts['g_decisions']+=1
        if not j:
            counts['g_ordinary_first']+=1
        if expected:
            best=sorted(expected)[int(u*len(expected))]
            assert d['probe']['pair_key']==best and d['target']==expected[best][0]
            assert d['target'] not in support
            counts['g_probes']+=1
            counts['g_probes_same_initial_mask']+=not any(d['mask'].values())
            used_pairs.add(best)
            used_masks.add(mask)
            u_count[best]+=1
        else:
            assert not d['probe'] and d['target']==inverse(support,u)
    commit(r['native_steps'])
    assert marker is None and last==r['native_steps']
    assert all(r['graph_end'][z]==g[z] for z in ('alpha','beta'))
    assert set(history)|used_pairs==set(r['ES_history'])
    for key,v in r['ES_history'].items():
        assert v['attempts']==history.get(key,{}).get('attempts',0)+u_count[key]
    counts['g_worlds_with_probes']+=bool(used_pairs)
    counts['g_one_decision_worlds']+=len(r['decisions'])==1


def signature(r):
    return tuple(r[k] for k in keys)


def behavioral_trace(r):
    return tuple(r[k] for k in ('actions','first_hit_steps','decisions','stop_reason','coverage'))


def read_many(path,pattern):
    for p in sorted(path.glob(pattern)):
        yield from rows(p)


def check_actor(actor):
    fit=int(actor[-8:])
    old=B/actor/'pro2'
    base=load(old/'start.json')['initial_graph']
    soft,changes=project(base)
    archived={(x['stream'],x['arm'],x['cut']):x['graph'] for x in load(old/'frozen_graphs.json')}
    drops={(x['stream'],x['arm']):{tuple(t) for t in x['drop_edges']}
           for x in load(OUT/'intervention_edges.json')['records'] if x['actor']==actor and x['cut']==64}
    controls={}
    shared={}
    for r in rows(old/'rows.jsonl.gz'):
        assert shared.setdefault((r['stream'],r['seed']),signature(r))==signature(r)
        if r['phase']=='evaluation':
            key=r['stream'],r['arm'],r['cut'],r['seed']
            controls[key]=behavioral_trace(r)
    assert len(controls)==1280
    counts=Counter()
    data=defaultdict(dict)
    action_ids=defaultdict(dict)
    g_running={s:(base,{}) for s in range(4)}
    g_crop={}
    g_edges=[]
    if not os.environ.get('B20_JOINT'):
        groups=('I','B','S')
    else:
        groups=('I','B','S',os.environ['B20_JOINT'])
    ckpt=None
    for group in groups:
        d=R/f'{group}_{fit}'
        receipt=load(d/'contract.json')
        assert receipt['fit']==fit and receipt['width']==32 and tuple(receipt['target_order'])==TS
        assert receipt['training_updates']==receipt['provider_calls']==0
        if ckpt is None:
            ckpt=receipt['checkpoint_sha256']
        assert ckpt==receipt['checkpoint_sha256']
        graph_map={}
        if group=='B':
            for r in read_many(d,'acq_*.jsonl.gz'):
                s,k=r['stream'],r['ordinal']
                assert r['arm']==G and r['actor']==actor and r['seed']==42130000+1000*s+k-1
                assert signature(r)==shared[s,r['seed']]
                assert g_running[s][0]==r['graph_start']
                uniforms(r)
                check_g(r,g_running[s][1],counts)
                g_running[s]=r['graph_end'],r['ES_history']
                if k in (16,64):
                    g_crop[s,G,k]=r['graph_end']
                    g_edges.append(dict(actor=actor,stream=s,cut=k,arm=G,
                        activated=sorted(active(r['graph_end'])-active(base)),
                        lost=sorted(active(base)-active(r['graph_end']))))
            graph_map=g_crop
            assert counts['g_ordinary_first']==256
            assert graph_map=={(x['stream'],x['arm'],x['cut']):x['graph'] for x in load(d/'g_snapshots.json')}
            pattern='eval_*.jsonl.gz'
        elif group=='S':
            graph_map={(s,'one_step_'+a,k):g for (s,a,k),g in archived.items() if k!=16}
            pattern='schedule_*.jsonl.gz'
        else:
            for s in range(4):
                if group=='I':
                    graph_map[s,'initial',0]=base
                    graph_map[s,'soft_only',0]=soft
                    graph_map[s,'initial_plus_stone',0]=edit(base,base,[ST],True)
                for arm in RULES:
                    g=archived[s,arm,64]
                    incoming={v for v in active(g) if v[1]==ST[1]}
                    assert not incoming or incoming==INC
                    if group=='I':
                        graph_map[s,arm,64]=g
                        graph_map[s,arm+'_restore_stone',64]=edit(g,base,incoming & {ST})
                        graph_map[s,arm+'_drop_spurious',64]=edit(g,base,drops[s,arm])
                    else:
                        graph_map[s,arm+'_restore_incoming',64]=edit(g,base,incoming)
                        graph_map[s,arm+'_restore_incoming_drop_spurious',64]=edit(g,base,incoming|drops[s,arm])
            assert graph_map=={(x['stream'],x['arm'],x['cut']):x['graph'] for x in load(d/'intervention_graphs.json')}
            pattern='edit_*.jsonl.gz'
        seen=set()
        for r in read_many(d,pattern):
            s,a,k,seed=(r[q] for q in ('stream','arm','cut','seed'))
            key=s,a,k,seed
            assert key not in seen
            seen.add(key)
            assert r['actor']==actor and r['phase']=='evaluation' and r['ordinal']==seed-42140000+1
            assert r['graph_start']==graph_map[s,a,k]
            assert shared[s,seed]==signature(r)
            uniforms(r)
            if group=='S':
                check_s(r,counts)
            if a=='soft_only':
                counts['soft_only_rows_labeled_raw']+=r['initialization']=='raw'
            if group=='I' and (a in RULES or a=='initial'):
                assert behavioral_trace(r)==controls[key]
                counts['old_behavior_exact']+=1
            if group not in ('B','S') and a not in ('initial','initial_plus_stone','soft_only'):
                src=next(x for x in RULES if a.startswith(x))
                if r['graph_start']==archived[s,src,k]:
                    assert behavioral_trace(r)==controls[s,src,k,seed]
                    counts['identical_edit_controls']+=a!=src
            label=a if a!=G else G+'_'+str(k)
            assert (s,seed) not in data[label]
            data[label][s,seed]=episode(r,verify=group!='S')
            if group=='S':
                data[label][s,seed]['eligible_mass']=sum(
                    1/len(d['eligible_max']) for d in r['decisions'] if ST[1] in d['eligible_max'])
            action_ids[label][s,seed]=bytes(r['actions'])
            counts[group+'_evaluation']+=1
        assert seen=={(*key,seed) for key in graph_map for seed in B_EVAL}
    # Add K16 controls solely for interpreting matched G at K16.
    for r in rows(old/'rows.jsonl.gz'):
        if r['phase']=='evaluation' and r['cut']==16:
            label=r['arm']+'_16'
            data[label][r['stream'],r['seed']]=episode(r)
            action_ids[label][r['stream'],r['seed']]=bytes(r['actions'])
    return actor,data,action_ids,counts,changes,g_edges


def compare(bank,actions,arm,control):
    byfit=defaultdict(dict)
    metrics=('placement','coverage','cow','requests','episode_request','episode_eligible')
    total=Counter()
    for actor in ACTORS:
        x=bank[actor][arm]
        y=bank[actor][control]
        assert x.keys()==y.keys() and len(x)==256
        total['different_action_paths']+=sum(actions[actor][arm][k]!=actions[actor][control][k] for k in x)
        for metric in metrics:
            differences=[x[k][metric]-y[k][metric] for k in x]
            byfit[metric][actor]=mean(differences)
            total[metric]=total[metric]+sum(differences)
            if metric=='placement':
                total['placement_gained']+=sum(d==1 for d in differences)
                total['placement_lost']+=sum(d==-1 for d in differences)
    return dict(total=dict(total),delta_per_row={k:paired_ci(v) for k,v in byfit.items()})


def main():
    assert __debug__
    with ProcessPoolExecutor(max_workers=4) as pool:
        files=list(pool.map(check_actor,ACTORS))
    bank={x[0]:x[1] for x in files}
    actions={x[0]:x[2] for x in files}
    counts=sum((x[3] for x in files), Counter())
    assert all(x[4]==files[0][4] for x in files)
    print(counts)
    arms=list(bank[ACTORS[0]])
    totals={a:grouped([r for actor in ACTORS for r in bank[actor][a].values()]) for a in arms}
    contrasts=[('initial_plus_stone','initial'),('soft_only','initial')]
    for arm in RULES:
        contrasts+=[(arm+suffix,arm) for suffix in ('_restore_stone','_drop_spurious')]
        if arm+'_restore_incoming' in arms:
            q=arm+'_restore_incoming'
            contrasts+=[(q,arm),(q,arm+'_restore_stone'),(q+'_drop_spurious',arm),
                        (q+'_drop_spurious',q),(q+'_drop_spurious',arm+'_drop_spurious')]
    for k in (16,64):
        contrasts+=[(G+'_'+str(k),a) for a in ['initial']+[x+('_16' if k==16 else '') for x in RULES]]
    contrasts+=[('one_step_'+a,a) for a in ['initial',*RULES]]
    out={}
    for a,b in contrasts:
        out[a+' vs '+b]=c=compare(bank,actions,a,b)
        summary=c['delta_per_row']['coverage']
        print(a,b,*(c['total'][m] for m in ('placement','requests','cow','coverage')),
              round(summary['mean'],4),[round(x,4) for x in summary['ci95']])
    emit('native22_independent.json',
        dict(verification=dict(counts),soft_only_changes=files[0][4],totals=totals,paired_contrasts=out))
    emit('g_new_edges.json',sum((x[5] for x in files),[]))


if __name__=='__main__':
    main()
