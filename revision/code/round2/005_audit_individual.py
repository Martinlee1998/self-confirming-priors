"""Read-only independent raw-to-aggregate and zero-dose checks."""
import json
from pathlib import Path
import individual_frozen as f
import eval_selector22 as e
records=[];reset={};total=0
for fit in e.FITS:
    folder=f.ROOT/f'fit_{fit}';summary=e.read(folder/'summary.json')
    assert summary['episodes']==144
    for proposal,q,cut in f.priors():
        path=folder/f'proposal_{proposal}.jsonl'
        assert e.sha(path)==summary['raw_sha256'][path.name]
        rows=[json.loads(s) for s in path.read_text().splitlines()];assert len(rows)==48
        a,b=rows[:24],rows[24:];total+=len(rows)
        assert [r['seed'] for r in a]==[r['seed'] for r in b]==list(f.SEEDS)
        for r in rows:
            assert reset.setdefault(r['seed'],r['reset_state_sha256'])==r['reset_state_sha256']
            assert len(r['actions'])==r['native_steps']<=1024
            assert r['coverage']==len(r['first_hit_steps'])
            assert r['graph_start']==r['graph_end'] and not r['paired_commits'] and not r['witnesses']
        if q[e.SWORD,e.COW]==.4:assert all(f.trace(x)==f.trace(y) for x,y in zip(a,b))
        for control,rr in [('raw',a),('focal_nonblocking',b)]:
            report=next(x for x in summary['rows'] if x['proposal']==proposal and x['control']==control)
            assert report['cow_hits']==sum(e.COW in x['first_hit_steps'] for x in rr)
            assert report['native_steps']==sum(len(x['actions']) for x in rr)
            assert report['mean_coverage']==sum(len(x['first_hit_steps']) for x in rr)/24
        ar,br=[next(x for x in summary['rows'] if x['proposal']==proposal and x['control']==c) for c in ('raw','focal_nonblocking')]
        records.append({'fit':fit,'proposal':proposal,'prior_p':q[e.SWORD,e.COW],'raw_cow':ar['cow_hits'],'nonblocking_cow':br['cow_hits'],
                        'raw_mean_coverage':ar['mean_coverage'],'nonblocking_mean_coverage':br['mean_coverage'],
                        'raw_only_cow':sum(e.COW in x['first_hit_steps'] and e.COW not in y['first_hit_steps'] for x,y in zip(a,b)),
                        'nonblocking_only_cow':sum(e.COW not in x['first_hit_steps'] and e.COW in y['first_hit_steps'] for x,y in zip(a,b)),
                        'raw_steps':ar['native_steps'],'nonblocking_steps':br['native_steps'],
                        'raw_blockers':ar['condition']['cow_blockers'],'nonblocking_blockers':br['condition']['cow_blockers']})
assert total==288 and len(reset)==24
e.save(f.ROOT/'independent_audit.json',{'passed':True,'episodes':288,'distinct_shared_maps':24,'zero_dose_bit_identical_episodes':48,'rows':records})
print(json.dumps(records,indent=2))
