"""Independent raw accounting and paired-graph replay; never changes panel evidence."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import eval_selector22 as e

out=e.HERE/'selector22_formal'
complete=e.read(out/'completion.json');published=e.read(out/'audit_summary.json')
def readlines(name):return [json.loads(s) for s in (out/name).read_text().splitlines()]
A,B,F=[readlines(n) for n in ('acquisition.jsonl','evaluation.jsonl','frozen_graphs.jsonl')]
assert len(A)==320 and len(B)==480 and len(F)==20
assert all(e.sha(out/name)==digest for name,digest in complete['sha256'].items())
keys=set();reset={};groups=defaultdict(list)
for phase,rows in [('acquisition',A),('frozen',B)]:
    for r in rows:
        key=(r['fit'],r['stream'],r['arm'],phase,r['seed']);assert key not in keys;keys.add(key)
        assert reset.setdefault(r['seed'],r['reset_state_sha256'])==r['reset_state_sha256']
        assert len(r['actions'])==r['native_steps']<=1024
        assert r['coverage']==len(r['first_hit_steps'])
        assert len(r['decisions'])<=24
        assert all(0<=a<17 for a in r['actions'])
        assert r['primitive_uniform_sha256']==e.digest(e.uniform_sequence(r['seed'],r['stream'],1,1024))
        assert r['decision_uniform_sha256']==e.digest(e.uniform_sequence(r['seed'],r['stream'],0,24))
        if phase=='frozen':
            assert r['graph_start']==r['graph_end'] and not r['paired_commits'] and not r['witnesses']
        else:
            start=r['graph_start'];alpha=np.array(start['alpha']);beta=np.array(start['beta'])
            hits=r['first_hit_steps']
            for x,sx in hits.items():
                for y,sy in hits.items():
                    if sx<sy:
                        alpha[e.IDX[x]*22+e.IDX[y]]+=1
                        beta[e.IDX[y]*22+e.IDX[x]]+=1
            for w in r['witnesses']:
                assert w['edge'][1] in hits and w['edge'][0] not in hits
                beta[e.IDX[w['edge'][0]]*22+e.IDX[w['edge'][1]]]+=w['beta_added']
            assert np.array_equal(alpha,np.array(r['graph_end']['alpha']))
            assert np.array_equal(beta,np.array(r['graph_end']['beta']))
        groups[(r['fit'],r['stream'],r['arm'],phase)].append(r)
checked=[]
for chain in published['chains']:
    for phase in ('acquisition','frozen'):
        rows=groups[(chain['fit'],chain['stream'],chain['arm'],phase)]
        hits=[r['first_hit_steps'] for r in rows]
        values={'n':len(rows),'cow_hits':sum(e.COW in h for h in hits),'sword_hits':sum(e.SWORD in h for h in hits),
                'native_steps':sum(len(r['actions']) for r in rows),'mean_distinct_achievements':sum(len(h) for h in hits)/len(rows),
                'cow_without_sword':sum(e.COW in h and e.SWORD not in h for h in hits),
                'strict_cow_before_sword':sum(e.COW in h and e.SWORD in h and h[e.COW]<h[e.SWORD] for h in hits),
                'achievements_by_goal':{t:sum(t in h for h in hits) for t in e.TARGETS}}
        for k,v in values.items():assert chain[phase][k]==v,(chain['fit'],chain['stream'],chain['arm'],phase,k)
        checked.append(dict(fit=chain['fit'],stream=chain['stream'],arm=chain['arm'],phase=phase,**values))
assert published['native_steps']==sum(len(r['actions']) for r in A+B)
e.save(e.HERE/'independent_mean_audit.json',{'passed':True,'raw_rows':800,'groups_checked':40,'paired_alpha_beta_replay':True,'aggregate_comparison':True,'distinct_maps':len(reset),'native_steps':published['native_steps'],'groups':checked})
print('Independent mean audit PASS:800 raw rows,40 groups, paired alpha/beta replay, fixed-graph and uniform hashes.')
