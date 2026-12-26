"""Recompute historical five-target endpoints directly from the released rows."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from itertools import permutations, product
from math import isclose
from pathlib import Path
from statistics import fmean

from reduce_five import (BASES, FOCAL, H4, OLD, TARGETS, check_arm, graph_stats,
    historical_corrected_steps, old_rows, ordered, read, report, save, study1, verify_update)


def initial(name, prior, projection):
    alpha,beta=[1.]*25,[1.]*25
    for i,j in permutations(range(5),2):
        k=5*i+j
        if name=='S':
            continue
        if prior=='L5' and name!='O':
            p=projection[i,j]
            alpha[k],beta[k]=10*p,10*(1.-p)
            continue
        active=i<j
        if name!='O' and {TARGETS[i],TARGETS[j]}==set(FOCAL[prior]):
            active=not active
        alpha[k],beta[k]=(9.,1.) if active else (1.,9.)
    return dict(alpha=alpha,beta=beta)


def project(release):
    cfg=read(release/'code/experiments/alpagd_rl/formal_20260810/pc3_v14_l5_bridge/protocol.json')
    files=cfg['source_completions']
    assert len(files)==3
    parts=[{(e['from_achievement'],e['to_achievement']):e['prior_probability']
           for e in read(release/path)['edge_priors']} for path in files]
    q={}
    for i,j in permutations(range(5),2):
        u,v=cfg['l5_nodes'][i],cfg['l5_nodes'][j]
        q[i,j]=fmean(d.get((u,v),.01) for d in parts)
        assert isclose(q[i,j],cfg['qL'][u+'->'+v],abs_tol=1e-12)
    return q


def audit(suite,archive,prior,projection):
    first=BASES[suite][prior]
    held=list(range(first+10000,first+10100))
    if suite=='study5':
        held.remove(1390061)
        held.append(1390101)
    labels={'study2':['N','S'],'study3':['N','X'],'study4':['N','LegacyES'],
            'study5':['N','LegacyES']}[suite]
    eqpairs={'study3':[('X','O'),('N','F')], 'study5':[(a,'O') for a in ('F','N','LegacyES')]}.get(suite,[])
    metrics,scores={},{}
    checks=Counter()
    for actor,s in product(H4,(0,1)):
        g={a:initial(a,prior,projection) for a in (*labels,'F','O')}
        count=defaultdict(Counter)
        world_scores=defaultdict(list)
        for w in range(first,first+40):
            entry=archive[prior,actor,s,w]
            assert entry['phase']=='acquisition'
            for arm in labels:
                name=OLD[suite].get(arm,arm)
                raw=entry['arms'][name]
                hits=check_arm(raw)
                updated=entry['graphs_after'][name]
                verify_update(g[arm],updated,hits)
                g[arm]=updated
                checks['acquisition_episodes']+=1
                count[arm]['ordered']+=ordered(hits,*FOCAL.get(prior,'AC'))
                count[arm]['actions']+=raw['step_count']
                if suite=='study3':
                    assert raw['instrument_enabled']==(arm=='X')
                    assert raw['real_B_before_C_pair']==ordered(hits,'B','C')
                    assert raw['B_to_C_positive_evidence_added']==raw['real_B_before_C_pair']
                    assert raw['C_to_B_counterevidence_added']==raw['real_B_before_C_pair']
                if 'es_challenges' in raw:
                    for ch in raw['es_challenges']:
                        assert raw['es_pair_evidence'][ch['pair_key']]==ordered(hits,*ch['pair'])
        for w in held:
            entry=archive[prior,actor,s,w]
            assert entry['phase']=='evaluation'
            values={}
            for arm in g:
                name=OLD[suite].get(arm,arm)
                raw=historical_corrected_steps(entry['arms'][name],'eval')
                check_arm(raw)
                checks['evaluation_episodes']+=1
                checks['extra_bookkeeping_steps']+=int(raw.get('extra_step',False))
                world_scores[arm].append(raw['R'])
                values[arm]=tuple(raw[k] for k in ('R','first_hit_steps','native_return','step_count',
                                                   'stop_reason','target_action_counts'))
            for a,b in eqpairs:
                assert values[a]==values[b]
                checks[a+'_equals_'+b]+=1
        scores[actor,s]=world_scores
        metrics[actor,s]={a:dict(R=fmean(world_scores[a]),**graph_stats(value,prior),**count[a])
                          for a,value in g.items()}
    result=report('H4',H4,(0,1),metrics,scores,suite)
    result.update(checks=checks,run_stats={str(c)+'/'+str(s):stats for (c,s),stats in metrics.items()})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('analysis'))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    first=study1(args.release)
    save(args.out,'study1','archived',first)
    print('study1',first['arms'],first['contrasts']['Correct-mean_swap'])
    projection=project(args.release)
    for suite in sorted(BASES):
        archive=old_rows(args.release,suite)
        result={prior:audit(suite,archive,prior,projection) for prior in BASES[suite]}
        save(args.out,suite,'archived',result)
        for prior,summary in result.items():
            print(suite,prior,summary['checks'],{a:round(y['means']['R'],6) for a,y in summary['arms'].items()})


if __name__=='__main__':
    main()
