"""Matched contribution of each achievement and request access under one-step selection."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from statistics import mean

from validate_native22 import (R, ACTORS, B, TS, N, ES, ST, rows, read_many,
                               load, emit, paired_ci, OUT, active)

PLACE=ST[1]


def summarize(r,lookahead):
    ds=r['decisions']
    h=r['first_hit_steps']
    costs=Counter()
    costs['rows']=1
    for i,d in enumerate(ds):
        support=d['ordinary_support']
        top=d['eligible_max'] if lookahead else support
        assert d['target'] in top and all(x in support for x in top)
        costs['decisions']+=1
        costs['first:'+d['target']]+=i==0
        costs['issued:'+d['target']]+=1
        costs['requested_hit:'+d['target']]+=d['target_hit']
        if PLACE in support:
            costs['eligible']+=1
            costs['eligible_at_reset']+=i==0
            costs['in_draw']+=PLACE in top
            costs['in_draw_at_reset']+=i==0 and PLACE in top
            costs['untied_winner']+=PLACE in top and len(top)==1
            if lookahead:
                costs['placement_unlocks_any']+=d['new_unlocks'][PLACE]>0
                costs['higher_gain_available']+=d['new_unlocks'][PLACE]<max(d['new_unlocks'].values())
            if d['target']==PLACE:
                costs['stone_already_collected']+=ST[0] in h and h[ST[0]]<=d['start_step']
                costs['requested_before_collection']+=ST[0] not in h or h[ST[0]]>d['start_step']
                if d['target_hit']:
                    costs['first_collection_inside_successful_request']+=h[ST[0]]>d['start_step']
    costs['placement_without_placement_request_hit']+=int(PLACE in h)-costs['requested_hit:'+PLACE]
    costs['first_collection_then_placement_selected']+=int(any(
        d['target']==PLACE and ST[0] in h and h[ST[0]]<=d['start_step'] for d in ds))
    return set(h),costs


def worker(actor):
    dirs=R/f'S_{actor[-8:]}'
    base={}
    for r in rows(B/actor/'pro2/rows.jsonl.gz'):
        if r['phase']=='evaluation' and r['cut'] in (0,64):
            base[r['stream'],r['arm'],r['seed']]=summarize(r,False)
    results={}
    for r in read_many(dirs,'schedule_*.jsonl.gz'):
        arm=r['source_arm']
        old=base.pop((r['stream'],arm,r['seed']))
        new=summarize(r,True)
        assert not any(x==PLACE for x,y in active(r['graph_start']))
        u,v,events=results.setdefault(arm,(Counter(),Counter(),Counter()))
        u.update(old[1]); v.update(new[1])
        for t in TS:
            marker=(t in old[0],t in new[0])
            events[t,marker]+=1
    assert not base
    return actor,results


def decompose(results,arm):
    old=sum((results[a][arm][0] for a in ACTORS),Counter())
    new=sum((results[a][arm][1] for a in ACTORS),Counter())
    def by_target(t):
        fit={a:results[a][arm][2] for a in ACTORS}
        names=('neither','gained','lost','both')
        obs={name:sum(c[t,marker] for c in fit.values())
             for name,marker in zip(names,product((False,True),repeat=2),strict=True)}
        assert sum(obs.values())==1024
        changes={a:(c[t,(False,True)]-c[t,(True,False)])/256 for a,c in fit.items()}
        def summ(src,scheduler):
            hits=obs['both']+obs['gained' if scheduler else 'lost']
            return dict(hits=hits,first_requests=src['first:'+t],requests=src['issued:'+t],
                        during_request=src['requested_hit:'+t],incidental=hits-src['requested_hit:'+t])
        return dict(target=t,ordinary=summ(old,False),one_step=summ(new,True),
                    total_difference=obs['gained']-obs['lost'],paired=obs,change=paired_ci(changes))
    impacts=sorted((by_target(t) for t in TS),key=lambda x:-x['total_difference'])
    totals=load(OUT/'native22_independent.json')['totals']
    for idx,src in ((0,old),(1,new)):
        label='one_step' if idx else 'ordinary'
        table=totals['one_step_'+arm if idx else arm]
        assert src['rows']==1024==sum(x[label]['first_requests'] for x in impacts)
        assert src['decisions']==sum(x[label]['requests'] for x in impacts)==table['totals']['decisions']
        assert all(table['target_hits'][x['target']]==x[label]['hits'] for x in impacts)
        assert all(x[label]['incidental']>=0 for x in impacts)
    delta=sum(x['total_difference'] for x in impacts)
    assert delta==totals['one_step_'+arm]['totals']['coverage']-totals[arm]['totals']['coverage']
    first=lambda c:{t:c['first:'+t] for t in TS if c['first:'+t]}
    print(arm,delta,first(old),first(new))
    for x in impacts[:3]+impacts[-3:]:
        print(x['target'],x['total_difference'],[round(y,4) for y in x['change']['ci95']])
    fields=['rows','decisions','eligible','eligible_at_reset','in_draw','in_draw_at_reset',
            'placement_unlocks_any','higher_gain_available','untied_winner','issued:place_stone',
            'requested_hit:place_stone','requested_before_collection','stone_already_collected',
            'first_collection_inside_successful_request','placement_without_placement_request_hit']
    diagram={t:[old[t],new[t]] for t in fields}
    print(diagram)
    return dict(total_difference=delta,target_contributions=impacts,placement=diagram)


def g_classification():
    records=load(OUT/'g_new_edges.json')
    pairs=load(OUT/'independent_witnesses.json')['ordered_pairs']
    certificates={(p['source'],p['target']):p for p in pairs}
    old={(p['source'],p['target']):p['classification'] for p in load(OUT/'edge_evidence.json')['edge_identities']}
    extra={}
    for row in records:
        categorization=Counter()
        for x,y in row['activated']:
            p=certificates[x,y]
            if (x,y) not in old:
                assert p['order_free'] and p['forward'] and p['reverse']
                extra[x+'->'+y]=dict(forward=p['first_witness'],
                                     reverse=certificates[y,x]['first_witness'],
                                     n_forward=p['forward'],n_reverse=p['reverse'])
            label=old.get((x,y),'spurious')
            assert p['order_free']==(label=='spurious')
            categorization[label]+=1
        row['counts']=dict(categorization)
    summary={}
    for k in (16,64):
        data=[r for r in records if r['cut']==k]
        assert len(data)==16
        counts={}
        for key in ('spurious','prerequisite'):
            values=[r['counts'].get(key,0) for r in data]
            rates={a:mean(r['counts'].get(key,0) for r in data if r['actor']==a) for a in ACTORS}
            counts[key]=dict(total=sum(values),graphs=sum(y>0 for y in values),
                             range=[min(values),max(values)],**paired_ci(rates))
        summary[k]=dict(focal=sum(list(ST) in r['activated'] for r in data),**counts)
    print('G',summary)
    emit('g_edge_classification.json',dict(summary=summary,new_identities=extra,by_stream=records))


if __name__=='__main__':
    assert __debug__
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=dict(pool.map(worker,ACTORS))
    emit('schedule_contributions.json',dict(
        interpretation='Each pair in placement: [ordinary, one_step]. Counts over 1024 paired episodes per graph family. Interval unit: four fitted actors.',
        by_graph={k:decompose(results,k) for k in ('initial',N,ES)}))
    g_classification()
