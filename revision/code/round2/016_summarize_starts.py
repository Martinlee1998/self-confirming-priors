"""Independent raw checks and sensitivity units; no training or policy selection."""
import hashlib, json, collections
from pathlib import Path
HERE=Path(__file__).resolve().parent
def get(path):return json.loads(path.read_text())
def mean(xs):return sum(xs)/len(xs) if xs else None
def signed_pair(a,b):return {'native_handoff':mean([y-x for x,y in zip(a,b)]),'n10_native_only':sum(x and not y for x,y in zip(a,b)),'n01_handoff_only':sum(y and not x for x,y in zip(a,b))}
def classify(row):
    req=row['target'];src={'B':'A','C':'B'}[req];pre=row['first_hit_steps'][src];goal=row['first_hit_steps'][req]
    assert row['steps']==len(row['actions17']) and 1<=row['steps']<=1000
    assert all(0<=a<17 for a in row['actions17']) and not row['weights_updated']
    assert all(v is None or 1<=v<=row['steps'] for v in row['first_hit_steps'].values())
    assert (row['end']=='target_hit')==(goal is not None) and (goal is None or goal==row['steps'])
    assert (row['end']!='timeout' or row['steps']==1000) and (row['end']!='terminal' or row['terminal'])
    return ('neither' if pre is None and goal is None else 'source_only' if goal is None else 'target_only' if pre is None else 'source_before_target' if pre<goal else 'tie' if pre==goal else 'reverse')
def counts(rows):
    labels=collections.Counter(classify(r) for r in rows)
    return dict(n=len(rows),source_before_target=labels['source_before_target'],source_only=labels['source_only'],target_only=labels['target_only'],ties=labels['tie'],reverse=labels['reverse'],neither=labels['neither'],
                target_hits=sum(r['first_hit_steps'][r['target']] is not None for r in rows),source_hits=len(rows)-labels['target_only']-labels['neither'],steps=sum(r['steps'] for r in rows),mean_return=mean([r['native_return'] for r in rows]),
                stops=dict(collections.Counter(r['end'] for r in rows)))
def main():
    folder=HERE/'start_formal';seeds=list(range(41200000,41200064));controllers=list(range(2026081911,2026081915));names=dict(A='place_table',B='make_wood_pickaxe',C='collect_stone',D='make_stone_pickaxe',E='collect_iron')
    assert sorted(p.name for p in folder.glob('world_*.json'))==[f'world_{s}.json' for s in seeds]
    data={};exclusions={};steps=0;planning=0;replays=0;extra=[];hashes={};receipts={}
    for seed in seeds:
        path=folder/f'world_{seed}.json';world=get(path);hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        eligible=world['eligible'];assert seed==world['seed'] and (eligible==(world['exclusion'] is None));shard=(seed-seeds[0])%4
        assert world['receipt']==get(folder/f'receipt_{shard}.json');receipts[shard]=world['receipt'];assert len(world['rows'])==(16 if eligible else 8)
        if not eligible:exclusions[seed]=world['exclusion']
        st={};unis={};planning+=world['planning_actions'];replays+=world['policy_replay_actions']
        if world['qualification_replay_actions'] is not None:replays+=world['qualification_replay_actions']
        else:extra.append(seed)
        for row in world['rows']:
            c,t,i=row['controller'],row['target'],row['condition'];k=(seed,c,t,i);assert k not in data;data[k]=row;steps+=row['steps'];classify(row)
            assert c in controllers and t in ('B','C') and i in ('native','pc3')
            assert row['start']==st.setdefault(i,row['start']); assert row['uniform_sha256']==unis.setdefault(c,row['uniform_sha256'])
            s=row['start'];assert not any(s['ach'][n] for n in names.values());assert s['native_step']==(len(world['prefix']) if i=='pc3' else 0)
            assert s['inventory']['wood']==(4 if i=='pc3' else 0)
        for c in controllers:
            for t in ('B','C'):
                for i in (('pc3','native') if eligible else ('native',)):assert (seed,c,t,i) in data
    for k in ['checkpoints','runner','historical_runner','torch','lock']:assert len({json.dumps(r[k],sort_keys=True) for r in receipts.values()})==1
    paired=[s for s in seeds if s not in exclusions];result=[]
    for c in controllers:
        for t in ('B','C'):
            a=[data[(s,c,t,'native')] for s in paired];b=[data[(s,c,t,'pc3')] for s in paired]
            result.append(dict(controller=c,target=t,native_all=counts([data[s,c,t,'native'] for s in seeds]),native_on_excluded_maps=counts([data[s,c,t,'native'] for s in exclusions]),native_paired=counts(a),handoff_paired=counts(b),
               paired_target_hit=signed_pair([x['first_hit_steps'][t] is not None for x in a],[x['first_hit_steps'][t] is not None for x in b]),
               paired_ordered_hit=signed_pair([classify(x)=='source_before_target' for x in a],[classify(x)=='source_before_target' for x in b])))
    full=dict(scheduled_source_maps=64,eligible_source_maps=len(paired),excluded_maps=exclusions,actual_policy_executions=len(data),distinct_checkpoints=4,
       notes='Same 64 native maps are reused across policies and requests. Handoff minus native computed only on eligible source maps. A reported target hit ends the request; reverse pairs impossible by design. Not independent training replications.',
       total_policy_actions=steps,prefix_planning_actions=planning,known_replay_actions=replays,unknown_failed_qualification_replay_cost_maps=extra,
       results_by_controller_target=result,raw_sha256=hashes,receipts=receipts)
    path=HERE/'start_results.json';path.write_text(json.dumps(full,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in full.items() if k not in ('raw_sha256','receipts','results_by_controller_target')}))
    for r in result:print(r['controller'],r['target'],r['native_paired']['source_before_target'],r['handoff_paired']['source_before_target'],r['native_paired']['target_hits'],r['handoff_paired']['target_hits'])
if __name__=='__main__':main()
