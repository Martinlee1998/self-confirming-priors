"""Post hoc mask/trace audit of multiple simultaneously refuted blockers in existing complete stable bank."""
from pathlib import Path
import json, collections
here=Path(__file__).resolve().parent
base=here.parents[1]/'revision_neucom_20261118_extension/experiments/native_determinism/recheck'
manifest=json.loads((base/'locked_manifest.json').read_text());slots={s['id']:s for s in manifest['slots'] if s['eligible']};nodes=manifest['nodes'];L=len(nodes)
out=[];total=0;chain_counts={};files=sorted((base/'formal').glob('*/*/stream_*/acquisition.jsonl'))
assert len(files)==56
for f in files:
    p=f.parts[-4];q={(e['source'],e['target']):e for e in slots[p]['edges']};active={k for k,e in q.items() if e['prior_probability']>.5}
    rows=[json.loads(l) for l in f.open(encoding='utf-8')];assert len(rows)==16
    stats=collections.Counter()
    for r in rows:
        total+=1;observed={n:t['step'] for t in r['trace'] for n in t['first_hits']};computed={(a,b) for a,b in active if b in observed and a not in observed}
        assert computed=={(w['source'],w['target']) for w in r['witnesses']};cursor=0
        for d in r['decisions']:
            b=d['selected'];begin=cursor;cursor+=d['response']['native_steps'];stats['decisions']+=1
            blockers=sorted(a for a,n in active if n==b and not d['mask'][a]);strict=sorted(a for a in blockers if (a,b) in computed)
            if len(blockers)>=2:stats['selected_with_two_or_more_unmet_blockers']+=1
            if d['probe'] and len(blockers)>=2:stats['probe_with_two_or_more_unmet_blockers']+=1
            if d['probe'] and len(strict)>=2 and b in observed and begin<observed[b]<=cursor:
                assert all(r['counts'][a]==0 for a in strict);stats['probed_command_hit_refutes_multiple_operational_blockers']+=1
                tags=[{'source':a,'initially_active':(a,b) in q and q[a,b]['prior_probability']>.5,'raw_type':q[a,b]['edge_type'] if (a,b) in q else None,'raw_p':q[a,b]['prior_probability'] if (a,b) in q else None} for a in strict]
                n=sum(t['initially_active'] for t in tags)
                if n>=2:stats['above_with_two_or_more_initially_active']+=1
                out.append(dict(file=f.relative_to(base).as_posix(),world_index=r['world_index'],seed=r['seed'],slot=p,selector=r['selector'],updater=r['updater'],stream=r['stream'],selected=b,begin_step=begin,hit_step=observed[b],end_step=cursor,
                                all_unmet_blockers=blockers,concurrently_refuted=tags,n_raw_initially_active=n))
        assert cursor==len(r['trace']);g=r['graph'];active={(a,b) for i,a in enumerate(nodes) for j,b in enumerate(nodes) if a!=b and g['alpha'][i*L+j]>g['beta'][i*L+j]}
    chain_counts[f.relative_to(base).as_posix()]=dict(stats)
assert total==896
categories={}
for cohort in ('all','all_paired_only','historical_paired_only'):
    inc=lambda k:cohort=='all' or ('_paired/' in k and (cohort=='all_paired_only' or 'historical_pro' in k))
    ss=collections.Counter()
    for k,v in chain_counts.items():
        if inc(k):ss.update(v)
    categories[cohort]=dict(ss)
data=dict(scope='Exploratory post hoc complete stable individual proposal acquisition; same maps/arms repeat; descriptive, not an estimate of prevalence or a trial of original Alg2.',all_scheduled=total,chain_counts=chain_counts,aggregates=categories,all_matching_events=out)
(here/'multiblocker_audit.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
print(categories);print('candidate illustrative case (first in historical blind+paired with >=2 originally active):',next((e for e in out if e['slot'].startswith('historical') and e['updater']=='paired' and e['n_raw_initially_active']>=2),None))
