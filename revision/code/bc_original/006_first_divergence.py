"""Audit the first observed scheduling difference; read only frozen, action-level logs."""
import argparse,collections,gzip,json
from pathlib import Path

FOCAL={'mean':('make_iron_sword','eat_cow'),'pro2':('collect_stone','place_stone')}

def trim(r):
    return {'draw':(r['reset_state_sha256'],r['decision_uniform_sha256'],r['primitive_uniform_sha256']),
            'actions':bytes(r['actions']),'hits':r['first_hit_steps'],'stop':r['stop_reason'],
            'decisions':[(d['target'],d['start_step'],d['end_step'],d['target_uniform'],
                          tuple(k for k,v in d['mask'].items()if v),tuple(d['ordinary_support']))for d in r['decisions']]}

def compare(a,b,source,target):
    assert a['draw']==b['draw']; left=a['decisions'];right=b['decisions'];first=None;prefix=True;drift=None
    for i,(x,y) in enumerate(zip(left,right)):
        same_state=(x[1]==y[1] and x[3]==y[3] and set(x[4])==set(y[4]) and a['actions'][:x[1]]==b['actions'][:y[1]])
        if not same_state and drift is None:drift=i+1
        prefix=prefix and same_state
        if x[0]!=y[0]:
            if prefix:assert x[5]!=y[5], 'different requests from the same uniform ordinary support'
            first=dict(decision=i+1,raw_request=x[0],learned_request=y[0],raw_step=x[1],learned_step=y[1],
                       matched_prefix=prefix,raw_draw=x[3],learned_draw=y[3],raw_achieved=list(x[4]),learned_achieved=list(y[4]),
                       raw_ordinary_support=list(x[5]),learned_ordinary_support=list(y[5]),
                       raw_focal_eligible=target in x[5],learned_focal_eligible=target in y[5],
                       raw_source_completed=source in x[4],learned_source_completed=source in y[4]);break
    if first is not None:
        if not prefix:kind='request_diff_after_state_or_action_drift'
        elif first['raw_request']==target:kind='focal_replaced'
        elif first['learned_request']==target:kind='focal_newly_requested'
        else:kind='other_requests'
    elif len(left)!=len(right):kind='unequal_request_count_after_common_goals'
    elif a['actions']!=b['actions'] or a['hits']!=b['hits'] or a['stop']!=b['stop']:kind='same_requests_different_outcome_or_actions'
    else:kind='no_request_difference'
    return dict(first_request_class=kind,first_changed_request=first,first_prefix_mismatch_decision=drift,
                raw_requests=len(left),learned_requests=len(right),raw_steps=len(a['actions']),learned_steps=len(b['actions']),
                raw_hit=target in a['hits'],learned_hit=target in b['hits'],raw_coverage=len(a['hits']),learned_coverage=len(b['hits']))

def run(root,ledger,summary,phase,partial):
    n=0; groups={};files=0
    with gzip.open(ledger,'xt',compresslevel=4) as w:
        for marker in sorted((root/'graph').rglob('complete.json')):
            fd=marker.parent;meta=json.loads((fd/'start.json').read_text());actor=meta['actor'];prior=meta['prior']
            if actor.startswith('continued_')!=(phase=='continued'):continue
            source,target=FOCAL[prior];nodes=meta['target_order'];i=nodes.index(source)*22+nodes.index(target);cells={}
            def probability(graph):return graph['alpha'][i]/(graph['alpha'][i]+graph['beta'][i])
            snapshots={(j['stream'],j['arm'],j['cut']):probability(j['graph'])for j in json.loads((fd/'frozen_graphs.json').read_text())}
            with gzip.open(fd/'rows.jsonl.gz','rt')as r:
                for line in r:
                    row=json.loads(line)
                    if row['phase']!='evaluation':continue
                    assert row['actor']==actor and row['prior']==prior and row['seed']==42140000+row['ordinal']-1
                    cell=cells.setdefault((row['stream'],row['seed']),{});key=(row['arm'],row['cut']);assert key not in cell;cell[key]=trim(row)
            assert len(cells)==len(meta['streams'])*64;files+=1
            for (stream,seed),c in sorted(cells.items()):
                assert set(c)=={('initial',0),('N_paired',16),('N_paired',64),('ES_paired',16),('ES_paired',64)}
                for arm,cut in sorted(k for k in c if k!=('initial',0)):
                    row=compare(c['initial',0],c[arm,cut],source,target);p0=snapshots[stream,'initial',0];p1=snapshots[stream,arm,cut]
                    row.update(actor=actor,prior=prior,stream=stream,seed=seed,arm=arm,cut=cut,focal_source=source,focal_target=target,
                               initial_focal_probability=p0,learned_focal_probability=p1);w.write(json.dumps(row,separators=(',',':'))+'\n');n+=1
                    key=(actor,prior,stream,arm,cut);g=groups.setdefault(key,collections.Counter());g['paired_maps']+=1;cl=row['first_request_class'];g[cl]+=1
                    direction='gain' if row['learned_hit'] and not row['raw_hit'] else 'loss' if row['raw_hit'] and not row['learned_hit'] else 'tie';g[direction]+=1;g[direction+'__'+cl]+=1
    assert all(g['paired_maps']==64 for g in groups.values());expected=4096 if phase=='continued' else 18432
    if not partial:assert n==expected
    out={'phase':phase,'partial':partial,'graph_shards':files,'paired_deployment_comparisons':n,'interpretation':'First recorded request discrepancy at an identical action/state/draw prefix when classified focal/other. This is a full-graph intervention; no individual edge is isolated.',
         'groups':[dict(zip(('actor','prior','stream','arm','cut'),k),**g)for k,g in sorted(groups.items())]}
    with summary.open('x')as f:json.dump(out,f,indent=2);f.write('\n')
    print('first-request ledger:',n,'comparisons;',len(groups),'groups')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('capacity_folder',type=Path);p.add_argument('--ledger',required=True,type=Path);p.add_argument('--summary',required=True,type=Path);p.add_argument('--continued',action='store_true');p.add_argument('--partial',action='store_true');a=p.parse_args()
    if a.ledger.exists() or a.summary.exists():raise FileExistsError('use fresh ledger and summary paths')
    run(a.capacity_folder,a.ledger,a.summary,'continued'if a.continued else 'original',a.partial)
