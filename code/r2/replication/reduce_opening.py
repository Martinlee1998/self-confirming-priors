"""Verify original controls and paired prefixes, then contrast the four schedules."""
import argparse
from collections import Counter
import csv
import gzip
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from opening_inputs import FITS, FIELDS, extract, refs
from opening22 import ARMS, FP

CONTRASTS={'EE-RR':(1,0,0,-1),'ER-RR':(0,1,0,-1),'EE-ER':(1,-1,0,0),
           'RE-RR':(0,0,1,-1),'EE-RE':(1,0,-1,0),'interaction':(1,-1,-1,1)}


def check_scores(r,inputs):
    names=inputs['targets']
    s=r['stream']
    graphs=inputs['graphs'][str(s)]
    assert r['graph_start']==r['graph_end']==graphs[r['arm'][1]]
    hits=r['first_hit_steps']
    assert r['coverage']==len(hits) and 0<len(r['actions'])==r['native_steps']<=1024
    assert all(1<=t<=r['native_steps'] for t in hits.values())
    assert 0<len(r['decisions'])<=24
    prev=0
    for j,d in enumerate(r['decisions']):
        assert not d['probe'] and not d['candidates']
        assert prev==d['start_step'] and 0<d['end_step']-prev<=192
        assert d['mask']=={k:v<=prev for k,v in ((x,hits.get(x,1025)) for x in names)}
        graph=graphs[r['arm'][int(j>0)]]
        remain={x for x in names if not d['mask'][x]}
        # Delete one unfinished target at a time and directly recount roots.
        def roots(left):
            return {x for x in left if not incoming[x]&left}
        incoming={x:{names[i] for i in range(22) if i!=k and graph['alpha'][22*i+k]>graph['beta'][22*i+k]}
                  for k,x in enumerate(names)}
        current=roots(remain)
        avail=d['ordinary_support']
        assert avail and d['fallback']==(not current)
        assert not current or avail==[x for x in names if x in current]
        scores={x:len(roots(remain-{x})-current) for x in avail} if current else {}
        winners=[x for x in avail if not scores or scores[x]==max(scores.values())]
        assert d['new_unlocks']==scores and d['eligible_max']==winners
        assert winners[min(int(d['target_uniform']*len(winners)),len(winners)-1)]==d['target']
        prev=d['end_step']
    assert prev==r['native_steps']


def load(root,fit,config):
    home=root/str(fit)
    meta=json.loads((home/'contract.json').read_bytes())
    assert meta['fit']==fit and meta['checkpoint']==config['checkpoint']
    assert meta['width']==32 and not meta['smoke']
    for bank in ('original','fresh'):
        seeds=config[bank+'_maps']
        data={}
        for path in sorted(home.glob(bank+'_*.jsonl.gz')):
            with gzip.open(path,'rt') as f:
                for line in f:
                    r=json.loads(line)
                    key=r['stream'],r['ordinal'],r['arm']
                    assert key not in data and seeds[key[1]-1]==r['seed']
                    assert r['phase']=='evaluation'
                    check_scores(r,config)
                    data[key]=r
        assert set(data)==set(product(range(4),range(1,65),ARMS))
        yield bank,data


def panel(fit,bank,data,rows,counts):
    for s,k in product(range(4),range(1,65)):
        paired={a:data[s,k,a] for a in ARMS}
        assert len({tuple(r[t] for t in FP) for r in paired.values()})==1
        history={}
        for a,r in paired.items():
            path=()
            for d in r['decisions']:
                path+=(d['target'],)
                l,h=d['start_step'],d['end_step']
                hits=sorted((x,n) for x,n in r['first_hit_steps'].items() if l<n<=h)
                segment=(l,h,bytes(r['actions'][l:h]),d['target_uniform'],d['reason'],hits)
                if path in history:
                    counts['shared']+=1
                    if segment!=history[path]:
                        counts['forks']+=1
                        break
                history[path]=segment
        first={a:r['decisions'][0]['target'] for a,r in paired.items()}
        assert first['EE']==first['ER'] and first['RR']==first['RE']
        changed=first['EE']!=first['RR']
        for a,r in paired.items():
            rows.append(dict(bank=bank,fit=fit,stream=s,seed=r['seed'],arm=a,
                             changed_first=int(changed),first=first[a],coverage=r['coverage'],
                             sapling=int(first[a]=='collect_sapling'),plant=int('place_plant' in r['first_hit_steps']),
                             placement=int('place_stone' in r['first_hit_steps']),actions=len(r['actions'])))


def summarize(rows,fits):
    res={}
    draws=np.array(list(product(range(len(fits)),repeat=len(fits))))
    def effect(x):
        lo,hi=np.quantile(x[draws].mean(axis=1),[.025,.975])
        return dict(by_fit=x.tolist(),mean=float(x.mean()),interval=[float(lo),float(hi)])
    for b in ('original','fresh'):
        cond=[r for r in rows if r['bank']==b]
        assert len(cond)==len(fits)*1024
        matrix=np.asarray([[sum(r['coverage'] for r in cond if r['fit']==f and r['arm']==a)
                            for a in ARMS] for f in fits])/256
        counts={a:{k:sum(r[k] for r in cond if r['arm']==a) for k in
                   ('changed_first','coverage','plant','placement','sapling','actions')} for a in ARMS}
        res[b]=dict(counts=counts,coverage={a:effect(matrix[:,i]) for i,a in enumerate(ARMS)},
                    effects={name:effect(matrix@w) for name,w in CONTRASTS.items()})
    return res


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('assets','root','out'):
        p.add_argument('--'+arg,required=True,type=Path)
    p.add_argument('--check-fit',type=int,choices=FITS)
    a=p.parse_args()
    if not __debug__:p.error('Run without -O')
    fits=[a.check_fit] if a.check_fit else list(FITS)
    rows=[]; totals=Counter()
    with ZipFile(a.assets/'Native22_records.zip') as old, ZipFile(a.assets/'Lookahead_records.zip') as new:
        for fit in fits:
            config=extract(old,new,fit)
            for bank,data in load(a.root,fit,config):
                panel(fit,bank,data,rows,totals)
                if bank=='original':
                    for tag,z in (('E',old),('R',new)):
                        for ref in refs(z,fit,tag):
                            r=data[ref['stream'],ref['ordinal'],tag+tag]
                            diff=[k for k in FIELDS if r[k]!=ref[k]]
                            totals['replays']+=1
                            if diff:
                                totals['changed']+=1
                                print('Different replay:',fit,r['seed'],r['stream'],tag,diff)
                print(fit,bank,totals,flush=True)
    assert totals['replays']==len(fits)*512 and not totals['forks'] and not totals['changed']
    if a.check_fit:return
    results=summarize(rows,fits)
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/'episodes.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    (a.out/'effects.json').write_text(json.dumps(dict(fits=fits,checks=totals,**results),indent=2)+'\n')
    for b,part in results.items():
        print(b,{k:v['mean'] for k,v in part['effects'].items()})


if __name__=='__main__':main()
