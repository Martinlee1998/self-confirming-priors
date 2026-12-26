"""Paired width-one versus width-32 comparison; identical N, maps, and draw streams."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean

from reduce_five import (H4, check_arm, exact_interval, graph_stats, read, save,
                         verify_update, world_interval)


def divergence(one, many):
    """Compare only common action prefixes under the same target history."""
    requests1={step:target for step,_,target,_ in one['decisions']}
    requests32={step:target for step,_,target,_ in many['decisions']}
    for t,(a,b) in enumerate(zip(one['actions'],many['actions'])):
        if requests1.get(t)!=requests32.get(t):
            return 'query_first', t
        if a!=b:
            return 'action_first', t+1
    assert one['step_count']==many['step_count']
    assert one['first_hit_steps']==many['first_hit_steps']
    assert one['native_return']==many['native_return']
    return 'identical', one['step_count']


def compare(suite,root,reference):
    paired=defaultdict(dict)
    scores=defaultdict(Counter)
    snapshots={}
    repairs=defaultdict(Counter)
    for actor in H4:
        a,b=root/suite/str(actor),reference/suite/str(actor)
        one,many=read(a/'complete.json'),read(b/'complete.json')
        assert not one['smoke'] and not many['smoke']
        assert one['actor']==many['actor']==actor and one['suite']==many['suite']==suite
        assert one['acquisition']==many['acquisition']==40
        assert one['evaluation']==many['evaluation']==100
        assert read(a/'model.json')==read(b/'model.json')
        p,q=read(a/'protocol.json'),read(b/'protocol.json')
        assert p['width']==1 and q['width']==32
        for key in ('actor','suite','device','torch','horizon','window','memory_clock'):
            assert p[key]==q[key]
        assert all(p['scripts'][k]==v for k,v in q['scripts'].items())
        bank=read(b/'bank.json')
        for prior,s in product(('P1','P2'),(0,1)):
            k=f'{prior}_{s}'
            end1=read(a/k/'freeze.json')
            end32=read(b/k/'freeze.json')['graphs']['N']
            r=repairs[prior]
            r['same_counts']+=end1==end32
            for label,graph in [('one',end1),('many',end32)]:
                stats=graph_stats(graph,prior)
                for field in ('full31','full5','direction_full','direction_partial'):
                    r[label+'_'+field]+=stats[field]
            previous=None
            values=[]
            for phase in ('acq','eval'):
                rec=scores[prior+'_'+phase]
                n=40 if phase=='acq' else 100
                assert len(bank[k][phase])==n
                for i,entry in enumerate(bank[k][phase],1):
                    w=entry['world']
                    path=f'{phase}_{w}.json'
                    x,y=read(a/k/path),read(b/k/path)
                    assert x['identity']==y['identity']==[prior,actor,s,w]
                    assert x['start_digest']==y['start_digest']==entry['digest']
                    assert x['ordinal']==y['ordinal']==i
                    assert x['phase']==y['phase']==phase
                    m1,m32=x['N'],y['arms']['N']
                    check_arm(m1)
                    check_arm(m32)
                    if phase=='acq':
                        assert x['before']==(previous if previous is not None else y['before']['N'])
                        verify_update(x['before'],x['after'],m1['first_hit_steps'])
                        previous=x['after']
                    else:
                        assert previous==end1==x['before']==x['after']
                        assert end32==y['before']['N']==y['after']['N']
                        values.append((m1['R'],m32['R']))
                    reason,nstep=divergence(m1,m32)
                    rec['episodes']+=1
                    rec['common_history_draws_compared']+=nstep
                    rec[reason]+=1
                    rec['R_changed']+=m1['R']!=m32['R']
                    rec['reward_changed']+=m1['native_return']!=m32['native_return']
                    if reason!='identical':
                        label=prior+'_'+phase
                        snapshots.setdefault(label,dict(identity=x['identity'],event=reason,
                                                       common_history_draws_compared=nstep))
            paired[prior][actor,s]=values
    effects={}
    for prior,chains in paired.items():
        ds={k:[y-x for x,y in rows] for k,rows in chains.items()}
        fits=[fmean(fmean(ds[c,s]) for s in (0,1)) for c in H4]
        effect=fmean(fits)
        effects[prior]=dict(mean_R_1=fmean(x for rows in chains.values() for x,y in rows),
                            mean_R_32=fmean(y for rows in chains.values() for x,y in rows),
                            difference_32_minus_1=effect,fit_differences=fits,
                            fit_interval=exact_interval(fits),
                            world_interval=world_interval([fmean(x) for x in zip(*ds.values(),strict=True)]))
    return dict(episodes=scores,graph_pairs=repairs,behavior=effects,first_divergence=snapshots)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',required=True,choices=['study2','study4'])
    parser.add_argument('--root',type=Path,default=Path('width1/formal'))
    parser.add_argument('--reference',type=Path,default=Path('results/formal'))
    parser.add_argument('--out',type=Path,default=Path('analysis'))
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    data=compare(args.suite,args.root,args.reference)
    save(args.out,args.suite,'width1_vs_32',data)
    print(data['behavior'],data['episodes'])
