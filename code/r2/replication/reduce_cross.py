"""Check paired trajectories and reduce the crossed native-controller comparison."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import itertools
import json
from pathlib import Path
import numpy as np

FITS = tuple(range(41101003, 41101011))
ACQ = (42410000, 42510000)
TEST = (42411000, 42511000)
ARMS = ('N_paired', 'ES_paired', 'G_paired')
SLOTS = ('1', 'pro_1', '2', 'pro_2', '3', 'pro_3', 'pro_4', 'pro_5', 'pro_6')
PREFIX = ('reset_state_sha256', 'reset_rgb_sha256', 'primitive_uniform_sha256',
          'decision_uniform_sha256')


def records(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        for line in f:
            yield json.loads(line)


def audit(r, histories, fingerprints, totals):
    actions = bytes(r['actions'])
    hits = r['first_hit_steps']
    assert r['coverage'] == len(hits) and len(actions) == r['native_steps']
    assert r['stream']==0 and 0<len(actions)<=1024
    fp = tuple(r[k] for k in PREFIX)
    assert fingerprints.setdefault(r['seed'],fp)==fp
    previous = 0
    prefix = ()
    for d in r['decisions']:
        t = d['end_step']
        assert d['start_step']==previous and 0<t-previous<=192
        prefix += (d['target'],)
        segment = (actions[previous:t],d['reason'],d['target_uniform'],
                   tuple(sorted((x,k) for x,k in hits.items() if previous<k<=t)))
        if prefix in histories:
            totals['shared_prefixes']+=1
            if histories[prefix]!=segment:
                totals['prefix_forks']+=1
                break
        else:
            histories[prefix]=segment
        previous=t
    else:
        assert previous==len(actions)
    totals[r['phase']]+=1
    totals['actions']+=len(actions)


def active(graph):
    return tuple(i for i,(a,b) in enumerate(zip(graph['alpha'],graph['beta'],strict=True)) if a>b)


def reduce_fit(d, fit, fingerprints, smoke=False):
    contract=json.loads((d/'contract.json').read_bytes())
    assert contract['fit']==fit and contract['width']==32 and contract['replay']['exact']
    assert tuple(contract['slots'])==SLOTS and contract['smoke']==smoke
    slots=SLOTS[:2] if smoke else SLOTS
    na,nt=(2,2) if smoke else (64,128)
    acqkeys=set(itertools.product(slots,(0,1),ARMS))
    initial,graphs={},{}
    tally=Counter()
    probes=defaultdict(Counter)
    for k in range(1,na+1):
        seen=set()
        histories=[{},{}]
        for r in records(d/f'acq_{k:03d}.jsonl.gz'):
            p,b,a=r['proposal'],r['acq_bank'],r['arm']
            key=(p,b,a)
            assert key not in seen and r['fit']==fit and r['phase']=='acquisition'
            assert r['ordinal']==k and r['seed']==ACQ[b]+k-1 and r['test_bank'] is None
            seen.add(key)
            audit(r,histories[b],fingerprints,tally)
            g=r['graph_start']
            if k==1:assert initial.setdefault(p,g)==g
            else:assert graphs[key]==g
            graphs[key]=r['graph_end']
            credits=r['ES_pair_credits']
            assert len(credits)==sum(bool(v['probe']) for v in r['decisions'])
            if a=='G_paired':assert not r['decisions'][0]['probe']
            probes[key].update(offers=len(credits),credited=sum(x['discriminating'] for x in credits))
        assert seen==acqkeys
    for p in slots:
        graphs[p,None,'fixed']=initial[p]
    testkeys=acqkeys|{(p,None,'fixed') for p in slots}
    cells=[]
    for t in (0,1):
        for k in range(1,nt+1):
            seen=set()
            histories={}
            for r in records(d/f'test{t}_{k:03d}.jsonl.gz'):
                p,b,a=r['proposal'],r['acq_bank'],r['arm']
                key=(p,b,a)
                assert key not in seen and r['fit']==fit and r['phase']=='frozen'
                assert r['ordinal']==k and r['seed']==TEST[t]+k-1 and r['test_bank']==t
                seen.add(key)
                audit(r,histories,fingerprints,tally)
                assert r['graph_start']==r['graph_end']==graphs[key]
                assert not any(x['probe'] for x in r['decisions'])
                cells.append((fit,p,b,t,r['seed'],a,r['coverage'],r['native_steps']))
            assert seen==testkeys
    done=json.loads((d/'complete.json').read_bytes())
    for key in ('actions','acquisition','frozen'):assert done[key]==tally[key]
    if tally['prefix_forks']:
        raise ValueError(f'Nonidentical coupled paths at fit {fit}: {dict(tally)}')
    counts=[(fit,p,b,a,x['offers'],x['credited']) for (p,b,a),x in probes.items()]
    return cells,counts,{k:active(v) for k,v in initial.items()},dict(tally)


def summarize(cells,probes,topologies,fits_in_order=FITS,indices=None):
    shape=(len(fits_in_order),len(SLOTS),2,2,128)
    values={a:np.full(shape,-1,dtype=np.int16) for a in (*ARMS,'fixed')}
    for fit,p,b,t,seed,a,v,_ in cells:
        values[a][fits_in_order.index(fit),SLOTS.index(p),slice(None) if b is None else b,t,seed-TEST[t]]=v
    assert all((x>=0).all() for x in values.values())
    if indices is None:indices=np.random.default_rng(20261231).integers(len(fits_in_order),size=(100000,len(fits_in_order)))
    classes=defaultdict(list)
    for i,p in enumerate(SLOTS):classes[topologies[p]].append(i)
    res={'initial_graphs':[[SLOTS[j] for j in block] for block in classes.values()],
         'coverage':{a:float(x.mean()) for a,x in values.items()},'contrasts':{},'challenges':{}}
    for a in ARMS:
        v=np.array([[o,c] for _,_,_,arm,o,c in probes if arm==a])
        res['challenges'][a]=dict(zip(('offers','credited'),v.sum(axis=0).tolist()))
    for a,b in [('G_paired','ES_paired'), *((a,'fixed') for a in ARMS),('G_paired','N_paired')]:
        delta=values[a]-values[b]
        fits=delta.mean(axis=(1,2,3,4))
        byproposal=delta.mean(axis=(0,2,3,4))
        crossed=delta.mean(axis=(1,4))
        ci=np.quantile(fits[indices].mean(axis=1),[.025,.975])
        res['contrasts'][a+' - '+b]=dict(
            delta=float(fits.mean()),fit_ci95=ci.tolist(),by_fit=dict(zip(fits_in_order,fits.tolist())),
            positive=int((fits>0).sum()),negative=int((fits<0).sum()),tied=int((fits==0).sum()),
            by_proposal=dict(zip(SLOTS,byproposal.tolist())),
            equal_initial_topology=float(np.mean([byproposal[ix].mean() for ix in classes.values()])),
            acquisition_by_test=crossed.mean(axis=0).tolist(),fit_acquisition_by_test=crossed.tolist())
    return res


def save_csv(d,name,header,data):
    with (d/name).open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(data)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--check-fit',type=int,choices=FITS)
    a=ap.parse_args()
    if not __debug__:raise RuntimeError('Use Python without -O')
    if a.smoke or a.check_fit:
        print(reduce_fit(a.root,a.check_fit or 41101001,{},a.smoke)[3])
        return
    if a.out is None:ap.error('Provide --out for the full panel')
    fingerprints={}
    totals={}
    cells,probes=[],[]
    topology=None
    for fit in FITS:
        c,p,g,t=reduce_fit(a.root/str(fit),fit,fingerprints)
        if topology is None:topology=g
        assert topology==g
        totals[fit]=t
        cells.extend(c)
        probes.extend(p)
        print(fit,t,flush=True)
    assert len(fingerprints)==384 and len(cells)==129024 and len(probes)==432
    res=summarize(cells,probes,topology)
    res['audit']=totals
    a.out.mkdir(parents=True,exist_ok=True)
    save_csv(a.out,'coverage.csv','fit proposal acquisition_bank test_bank map arm coverage steps',cells)
    save_csv(a.out,'challenges.csv','fit proposal acquisition_bank arm offers credited',probes)
    (a.out/'crossed.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('G minus ES:',res['contrasts']['G_paired - ES_paired']['delta'])


if __name__=='__main__':
    main()
