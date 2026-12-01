"""Reconstruct all paired updates from primitive first-hit logs (stdlib only)."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path

S,T = 'collect_stone','place_stone'
LEARN, FROZEN = ('N','ES'),('raw','one_edge','N','ES')


def main(base,src,smoke=False):
    proposal=json.loads(src.read_text(encoding='utf8'))
    nodes=sorted(x['achievement_id'] for x in proposal['node_priors']);n=len(nodes)
    q={(z['from_achievement'],z['to_achievement']):z['prior_probability'] for z in proposal['edge_priors']}
    assert n==22 and not any(b==T for a,b in q)
    a0=[10*q.get((a,b),.01) for a in nodes for b in nodes]
    b0=[10*(1-q.get((a,b),.01)) for a in nodes for b in nodes]
    ix=lambda a,b:n*nodes.index(a)+nodes.index(b)
    fi=ix(S,T)
    def graphcheck(g,a,b):
        assert all(math.isclose(x,y) for x,y in zip(g['alpha'],a))
        assert all(math.isclose(x,y) for x,y in zip(g['beta'],b))
        assert not any(g['pending_positive']) and not any(g['pending_counter'])
    def reset_mass(a,b):
        roots=[v for j,v in enumerate(nodes) if not any(i!=j and a[i*n+j]>b[i*n+j] for i in range(n))]
        assert roots
        return 1/len(roots) if T in roots else 0.
    outputs=[]
    for s in ((0,) if smoke else (0,1)):
        folder=base/str(s);assert json.loads((folder/'complete.json').read_text())['smoke']==smoke
        ap={k:a0.copy() for k in FROZEN};bp={k:b0.copy() for k in FROZEN}
        ap['one_edge'][fi]=9.9;bp['one_edge'][fi]=10*(1-.99)
        for phase in ('acquisition','frozen'):
            learn=phase=='acquisition'
            arms=LEARN if learn else FROZEN
            by_arm={k:Counter() for k in arms};gates={};seen=set()
            seeds=([41329900 if learn else 41329901] if smoke else
                   range(41321000+100*s,41321064+100*s) if learn else range(41324000,41324032))
            with gzip.open(folder/(phase+'.jsonl.gz'),'rt') as f:
                for line in f:
                    r=json.loads(line);arm=r['arm'];seed=r['seed'];a,b=ap[arm],bp[arm]
                    assert arm in arms and seed in seeds and r['ordinal']==list(seeds).index(seed)+1
                    assert r['stream']==s and r['mutable']==learn and (seed,arm) not in seen
                    seen.add((seed,arm));g=(r['reset'],r['uniform_digest'])
                    assert gates.setdefault(seed,g)==g
                    counter=by_arm[arm];h={}
                    for ti,(_,first,reward,done) in enumerate(r['trace'],1):
                        counter['native_return_sum']+=reward
                        for v in first:
                            assert v not in h
                            h[v]=ti
                    assert h==r['first_hits'] and (T not in h or S in h and h[S]<h[T])
                    d=r['decisions']; assert d[0]['ordinary_distribution'][nodes.index(T)]==reset_mass(a,b)
                    assert not any(d[0]['mask'].values()) and len(d)<=24 and len(r['trace'])<=1024
                    p=[z for z in d if z['target']==T and not z['mask'][S]]
                    steps=0
                    for z in d:
                        assert z['start']==steps and z['mask']=={v:v in h and h[v]<=steps for v in nodes}
                        assert abs(sum(z['ordinary_distribution'])-1)<1e-9
                        steps+=z['result']['native_steps']
                        if not learn or arm=='N': assert z['probe'] is None
                    assert steps==len(r['trace'])
                    counter.update(dict(worlds=1,placements=int(T in h),collections=int(S in h),
                          achieved_total=len(h),steps=steps,requests=len(d),strict_pairs=int(T in h),
                          premature_requests=len(p),premature_worlds=int(bool(p)),premature_steps=sum(z['result']['native_steps'] for z in p),
                          successful_premature=sum(z['result']['success'] for z in p),
                          premature_first=int(d[0]['target']==T),challenges=sum(z['probe'] is not None for z in d)))
                    if learn:
                        for x in h:
                            for y in h:
                                if h[x]<h[y]:a[ix(x,y)]+=1;b[ix(y,x)]+=1
                        graphcheck(r['graph_after'],a,b)
                    else: assert r['graph_after'] is None and r['commit'] is None
                    assert math.isclose(r['focal'],a[fi]/(a[fi]+b[fi]))
            assert seen=={(seed,arm) for arm in arms for seed in seeds}
            graphs=json.loads((folder/'graphs.json').read_text())
            for arm in arms:
                a,b=ap[arm],bp[arm];graphcheck(graphs[arm],a,b)
                c=by_arm[arm]
                c.update(reset_place_mass=reset_mass(a,b),focal_probability=a[fi]/(a[fi]+b[fi]))
                c['other_changed_active_edges']=sum((a[k]>b[k])!=(a0[k]>b0[k]) for k in range(n*n) if k!=fi)
                outputs.append(dict(phase=phase,stream=s,arm=arm,**c))
    return outputs


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('raw',type=Path);p.add_argument('proposal',type=Path)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args();print(json.dumps(main(a.raw,a.proposal,a.smoke),indent=2))
