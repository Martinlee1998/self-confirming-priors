"""Classify B20 additions, audit all primary snapshots, and reduce paired frozen records."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product, permutations
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean

from witness_audit import ROOT, OUT, ACTORS, B, B_EVAL, R3, TS, I, RULES, ST, PUBLIC, emit, rows, read

TARGET = ST[1]
DIRECT = [('collect_wood','place_table'),('place_table','make_wood_pickaxe'),
          ('make_wood_pickaxe','collect_stone'),('make_wood_pickaxe','collect_coal'),
          ST, ('collect_stone','make_stone_pickaxe'),
          ('collect_sapling','place_plant'),('place_plant','eat_plant')]
RULE_SOURCE = Path(os.environ.get('B20_CRAFTER',ROOT/'.venv-windows-native/Lib/site-packages/crafter'))
REPO = Path(os.environ.get('B20_REPO',ROOT))


def physical_paths():
    # This subset suffices to adjudicate the observed additions; not a complete game DAG.
    paths = {(a,b):[a,b] for a,b in DIRECT}
    for bridge in TS:
        for src,dst in permutations(TS,2):
            if (src,bridge) in paths and (bridge,dst) in paths:
                paths.setdefault((src,dst),paths[src,bridge]+paths[bridge,dst][1:])
    return paths


def engine():
    if PUBLIC:
        return {'env.py':'a728d30479c4c0b2a3fe39505169af4a861e114132bde76d6c05d235da0171b6',
                'worldgen.py':'135599bea2a2f05c5e83be19a73cab7e0fe79ec15bdb72123671d44d351e1cfa',
                'data.yaml':'41ec28a266e74d7f98e0b7381ff5f11ed491c2a6cf39a460eda8bbd751b8630f',
                'objects.py':'415aa49964639f3ae6b03372d588476fcfc4cafd6fd8b04a2d19b0fd6752b161'}
    src = json.loads(read(B.parent/'engineering_KAT.json'))['identity']['source_sha256']
    names = ('env.py','worldgen.py','data.yaml','objects.py')
    return {n:next(h for p,h in src.items() if p.endswith('/crafter/'+n)) for n in names}


def verify_engine():
    hashes = engine()
    for n,h in hashes.items():
        assert hashlib.sha256((RULE_SOURCE/n).read_bytes()).hexdigest()==h
    return hashes


def adjudicate(records):
    paths=physical_paths()
    all_new=set(tuple(e) for r in records for e in r['activated'])
    registry = {}
    for mode in ['independent','descriptive']:
        ledger=json.loads(read(OUT/(mode+'_witnesses.json')))['ordered_pairs']
        assert len(ledger)==462
        registry[mode]={(r['source'],r['target']):r for r in ledger}
    evidence=[]
    classes={}
    for a,b in sorted(all_new):
        e=a,b
        fw=registry['independent'][e]
        rv=registry['independent'][b,a]
        full=registry['descriptive'][e]
        assert fw['order_free']==full['order_free']
        if e in paths:
            assert full['reverse']==0
            label='prerequisite'
        elif e[::-1] in paths:
            assert full['forward']==0
            label='reversed'
        elif fw['order_free']:
            assert fw['forward'] and fw['reverse']
            for report,pair in [(fw,e),(rv,e[::-1])]:
                w=report['first_witness']
                assert w['steps'][0]<w['steps'][1]
                # A wake-up is a state transition and need not have a dedicated action.
                for t,primitive in zip(pair,w['action_ids_at_hits'],strict=True):
                    if t!='wake_up':
                        assert primitive=={'place_plant':10,'place_table':8,'make_wood_pickaxe':11}.get(t,5)
            label='spurious'
        else:
            label='unresolved'
        classes[e]=label
        evidence.append(dict(source=a,target=b,classification=label,physical_chain=paths.get(e,paths.get(e[::-1])),
                             independent_forward_count=fw['forward'],independent_reverse_count=fw['reverse'],
                             forward=fw['first_witness'],reverse=rv['first_witness'],
                             all_forward_count=full['forward'],all_reverse_count=full['reverse']))
    emit('edge_evidence.json',dict(engine=verify_engine(),edge_identities=evidence))
    for r in records:
        r['by_class'] = {label:[e for e in r['activated'] if classes[tuple(e)]==label]
                         for label in ('prerequisite','reversed','spurious','unresolved')}
        assert r['by_class']['spurious']==r['drop_edges']
        incoming={a for a,b in r['activated'] if b==TARGET}
        assert not incoming or incoming=={'collect_stone','collect_wood','place_table','make_wood_pickaxe'}
    return classes


def paired_ci(byfit):
    assert set(byfit)==set(ACTORS)
    v = list(byfit.values())
    draws=sorted(sum(x)/4 for x in product(v,repeat=4))
    def at(p):
        z=p*255
        return draws[int(z)]+(draws[math.ceil(z)]-draws[int(z)])*(z-int(z))
    return dict(mean=mean(v),ci95=[at(.025),at(.975)],fit_means=byfit)


def reduce_edges(records):
    summary={}
    for arm,k in product(RULES,(16,64)):
        rs=[r for r in records if r['arm']==arm and r['cut']==k]
        assert len(rs)==16
        out={}
        for name in ('activated','lost','prerequisite','spurious','reversed','unresolved'):
            def links(r):
                return r[name] if name in r else r['by_class'][name]
            n=[len(links(r)) for r in rs]
            ids=Counter('->'.join(e) for r in rs for e in links(r))
            out[name]=dict(total=sum(n),graphs=sum(bool(x) for x in n),range=[min(n),max(n)],
                           identities=dict(sorted(ids.items())),distinct=len(ids),
                           **paired_ci({a:mean(len(links(r)) for r in rs if r['actor']==a) for a in ACTORS}))
        out['focal_recovered']=sum(list(ST) in r['activated'] for r in rs)
        summary[f'{arm}_{k}']=out
    return summary


def check_support(d,mask,g):
    assert not d['probe'] and d['mask']==mask
    left=[x for x in TS if not mask[x]]
    def prob(a,b):
        ix=22*I[a]+I[b]
        return g['alpha'][ix]/(g['alpha'][ix]+g['beta'][ix])
    available=[b for b in left if not any(prob(a,b)>.5 for a in left if a!=b)]
    fallback=not available
    if fallback:
        v={b:sum(prob(a,b) for a in left if a!=b) for b in left}
        available=[b for b in left if math.isclose(v[b],min(v.values()),abs_tol=1e-12)]
    assert available==d['ordinary_support'] and d['target'] in available
    c=0
    for target in available:
        c+=1/len(available)
        if d['target_uniform']<c:
            break
    assert target==d['target']
    return fallback


def episode(r,verify=True):
    h=r['first_hit_steps']
    ds=r['decisions']
    assert len(h)==r['coverage'] and len(r['actions'])==r['native_steps']<=1024
    assert r['graph_start']==r['graph_end']
    assert not r['paired_commits'] and not r['witnesses']
    assert 0<len(ds)<=24
    req=avail=selected_hit=waiting=fallback=0
    mined_during_successful_request=0
    stone_at_query=0
    mass=0.
    last=0
    for d in ds:
        assert d['start_step']==last and 0<d['end_step']-last<=192
        mask={t:h.get(t,1025)<=last for t in TS}
        if verify:
            fallback+=check_support(d,mask,r['graph_start'])
        last=d['end_step']
        assert d['target_hit']==(d['start_step']<h.get(d['target'],1025)<=last)
        if not mask[TARGET]:
            waiting+=1
            stone_at_query+=int(mask['collect_stone'])
        if TARGET in d['ordinary_support']:
            avail+=1
            mass+=1/len(d['ordinary_support'])
        if d['target']==TARGET:
            req+=1
            selected_hit+=int(d['target_hit'])
            if d['target_hit']:
                assert h['collect_stone']<h[TARGET]
                mined_during_successful_request+=int(h['collect_stone']>d['start_step'])
    assert last==r['native_steps']
    hit=int(TARGET in h)
    assert 0<=selected_hit<=hit and 0<=req<=avail<=waiting
    choose='requested' if req else 'eligible_not_requested' if avail else 'never_eligible'
    if hit:
        choose+='_hit_in_window' if selected_hit else '_hit_incidental'
    else:
        choose+='_miss'
    return dict(coverage=len(h),placement=hit,cow=int('eat_cow' in h),
                first_stone_during_successful_placement_request=mined_during_successful_request,
                episode_request=int(req>0),episode_eligible=int(avail>0),requests=req,
                stone_collected=int('collect_stone' in h),queries_after_stone_before_placement=stone_at_query,
                stone_then_query=int(stone_at_query>0),
                eligible_windows=avail,eligible_unselected_windows=avail-req,
                unavailable_windows=waiting-avail,eligible_mass=mass,request_window_hits=selected_hit,
                incidental_hits=hit-selected_hit,decisions=len(ds),fallbacks=fallback,category=choose,
                target_hits={t:int(t in h) for t in TS})


def replay_actor(actor):
    folder=B/actor/'pro2'
    s=json.loads(read(folder/'start.json'))
    base=s['initial_graph']
    graphs={(r['stream'],r['arm'],r['cut']):r['graph'] for r in json.loads(read(folder/'frozen_graphs.json'))}
    running={(stream,arm):base for stream,arm in product(range(4),RULES)}
    matched={}
    acq=Counter()
    episodes={}
    for r in rows(folder/'rows.jsonl.gz'):
        seed, stream, arm, cut = (r[k] for k in ('seed','stream','arm','cut'))
        assert r['actor']==actor and r['prior']=='pro2'
        identity=tuple(r[k] for k in ('reset_state_sha256','decision_uniform_sha256','primitive_uniform_sha256'))
        assert matched.setdefault((seed,stream),identity)==identity
        if r['phase']=='acquisition':
            acq[stream,arm]+=1
            k=acq[stream,arm]
            assert seed==42130000+1000*stream+k-1 and k==r['ordinal']
            assert running[stream,arm]==r['graph_start']
            a,b=(list(r['graph_start'][q]) for q in ('alpha','beta'))
            h=r['first_hit_steps']
            for x,y in permutations(h,2):
                if h[x]<h[y]:
                    a[I[x]*22+I[y]]+=1
                    b[I[y]*22+I[x]]+=1
            end=r['graph_end']
            for arr,q in ((a,'alpha'),(b,'beta')):
                assert all(abs(l-u)<1e-10 for l,u in zip(arr,end[q],strict=True))
            running[stream,arm]=end
            if k in (16,64):
                assert graphs[stream,arm,k]==end
        else:
            assert r['phase']=='evaluation' and seed in B_EVAL and r['graph_start']==graphs[stream,arm,cut]
            key=stream,arm,cut,seed
            assert key not in episodes
            episodes[key]=episode(r)
    assert len(episodes)==1280 and len(acq)==8 and set(acq.values())=={64}
    return actor,episodes


def grouped(es):
    numeric=[k for k in es[0] if k not in ('category','target_hits')]
    return dict(episodes=len(es), totals={k:sum(r[k] for r in es) for k in numeric},
                categories=dict(Counter(r['category'] for r in es)),
                target_hits={t:sum(r['target_hits'][t] for r in es) for t in TS})


def behavior():
    with ProcessPoolExecutor(max_workers=4) as pool:
        bank=dict(pool.map(replay_actor,ACTORS))
    output={}
    fitted=[]
    for arm,k in [('initial',0)]+list(product(RULES,(16,64))):
        change=defaultdict(list)
        all_eps=[]
        transitions=Counter()
        for a,stream in product(ACTORS,range(4)):
            eps=[bank[a][stream,arm,k,s] for s in sorted(B_EVAL)]
            refs=[bank[a][stream,'initial',0,s] for s in sorted(B_EVAL)]
            fitted.append(dict(actor=a,stream=stream,arm=arm,cut=k,**grouped(eps)))
            all_eps+=eps
            for r,f in zip(eps,refs,strict=True):
                transitions[f['category']+' -> '+r['category']]+=1
            for m in ('coverage','placement','cow','episode_request','episode_eligible','requests','eligible_mass'):
                change[m,a].append(mean(r[m]-f[m] for r,f in zip(eps,refs,strict=True)))
        intervals={m:paired_ci({a:mean(change[m,a]) for a in ACTORS}) for m in sorted(set(m for m,_ in change))}
        output[f'{arm}_{k}']=dict(**grouped(all_eps),versus_fixed=intervals,paired_category_transitions=dict(transitions))
    reference=json.loads(read(REPO/'revision/final/uncertainty/b9b_fit_uncertainty_and_requests.json'))['enriched_']
    for arm,m in product(RULES,('coverage','placement','cow')):
        got=output[f'{arm}_64']['versus_fixed'][m]
        old=reference[arm+'-fixed:'+m]
        assert got['mean']==old['mean'] and got['ci95']==old['ci95'] and got['fit_means']==old['unit_values']
    emit('behavior_by_stream.json',fitted)
    return output


def soft_panel():
    data={}
    for fit in (41101001,41101002):
        for r in rows(R3/f'fresh_{fit}/trajectories.jsonl.gz'):
            assert r['phase']=='frozen' and r['fit']==fit and r['stream']==0
            key=fit,r['condition'],r['arm'],r['seed']
            assert key not in data
            forced_hit=sum(d['target']=='eat_cow' and d['target_hit'] for d in r['decisions'])
            assert forced_hit<=int('eat_cow' in r['first_hit_steps'])
            data[key]=(tuple(r[k] for k in ('reset_state_sha256','decision_uniform_sha256','primitive_uniform_sha256')),
                       dict(coverage=len(r['first_hit_steps']),cow_hits=int('eat_cow' in r['first_hit_steps']),
                            cow_incidental=int('eat_cow' in r['first_hit_steps'])-forced_hit,
                            cow_requests=sum(d['target']=='eat_cow' for d in r['decisions'])))
            assert r['graph_start']==r['graph_end'] and r['coverage']==len(r['first_hit_steps'])
    assert len(data)==576
    cells=[]
    for fit,prior in product((41101001,41101002),sorted({p for _,p,_,_ in data})):
        raw=[]; soft=[]
        for seed in range(41304000,41304024):
            f,x=data[fit,prior,'raw_fixed',seed]
            g,y=data[fit,prior,'projected_fixed',seed]
            assert f==g
            raw.append(x);soft.append(y)
        cells.append(dict(fit=fit,prior=prior,
                          **{m:dict(raw=sum(r[m] for r in raw),soft=sum(r[m] for r in soft),
                                    delta_per_world=mean(y[m]-x[m] for x,y in zip(raw,soft,strict=True)))
                             for m in raw[0]}))
    result={}
    for m in ('coverage','cow_hits','cow_requests','cow_incidental'):
        ds=[r[m]['delta_per_world'] for r in cells]
        result[m]=dict(raw=sum(r[m]['raw'] for r in cells),soft=sum(r[m]['soft'] for r in cells),
                       mean_delta_per_world=mean(ds),positive=sum(x>0 for x in ds),
                       tied=ds.count(0),negative=sum(x<0 for x in ds))
    return dict(arm_rows=288,policy_proposal_cells=12,distinct_maps=24,results=result,cells=cells)


def main():
    edges=json.loads(read(OUT/'intervention_edges.json'))['records']
    classifications=adjudicate(edges)
    emit('classified_by_stream.json',edges)
    summary=reduce_edges(edges)
    emit('edge_summary.json',summary)
    print('Classification', Counter(classifications.values()),flush=True)
    for key,r in summary.items():
        print(key,r['spurious'],flush=True)
    soft=soft_panel()
    print('Soft',soft['results'],flush=True)
    emit('soft_contrast.json',soft)
    frozen=behavior()
    emit('frozen_summary.json',frozen)
    for key,r in frozen.items():
        print(key,r['totals'],r['categories'],r['versus_fixed']['coverage'],flush=True)


if __name__=='__main__':
    main()
