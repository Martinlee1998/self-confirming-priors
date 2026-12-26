"""Where does each fixed delay spend its first opportunity to challenge?"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

GOALS = 'ABCDE'
SWAPS = {'P1':'AB','P2':'BC','CD':'CD','DE':'DE'}
DELAYS = {'ES':0,'G':1,'Delay2':2,'Delay3':3}
FITS = {'PPO':range(2026081911,2026081915),'BC':(29001101,29001102)}


def summarize(root, prior, fit, stream):
    a, b = SWAPS[prior]
    depth = GOALS.index(a)
    prefix = '1'*depth + '0'*(5-depth)
    reverse = 5*GOALS.index(b) + GOALS.index(a)
    path = root/str(fit)/f'{prior}_{stream}'
    counts = {r:Counter() for r in ('N',*DELAYS)}
    files = sorted(path.glob('acq_*.json'))
    assert len(files) == 40
    for f in files:
        row = json.loads(f.read_bytes())
        assert row['phase']=='acq' and row['identity'][:3]==[prior,fit,stream]
        for rule,c in counts.items():
            out, before = row['arms'][rule], row['before'][rule]
            active = before['alpha'][reverse] > before['beta'][reverse]
            hits = out['first_hit_steps']
            reached = all(hits[g] is not None for g in GOALS[:depth])
            got_a = hits[a] is not None
            got_b = hits[b] is not None
            assert not got_b or (got_a and hits[a]<hits[b])
            assert not got_a or reached
            qs = out['decisions']
            assert qs[0][1]=='00000'
            assert all(q[1]=='1'*q[1].count('1')+'0'*q[1].count('0') for q in qs)
            focal = [q for q in qs if q[2]==a and q[3]==a+'|'+b]
            assert len(focal)<=1
            at_prefix = any(q[1]==prefix for q in qs)
            c['worlds'] += 1
            c['reached_prefix'] += reached
            c['queried_at_prefix'] += at_prefix
            c['obtained_first'] += got_a
            c['ordered'] += got_b
            c['focal_challenge'] += bool(focal)
            c['first_query_ordinary_A'] += qs[0][2:]==['A',None]
            c['second_query_after_A_only'] += len(qs)>1 and qs[1][1]=='10000'
            c['opened_on_prefix'] += rule in DELAYS and len(qs)>DELAYS[rule] and qs[DELAYS[rule]][1]==prefix
            c['wrong_active'] += active
            c['wrong_reached'] += active and reached
            c['wrong_prefix_query'] += active and at_prefix
            c['wrong_focal_challenge'] += active and bool(focal)
            c['wrong_focal_challenge_with_order'] += active and bool(focal) and got_b
            c['wrong_order_observed'] += active and got_b
            c['first_query_challenged'] += qs[0][3] is not None
            if rule in DELAYS:
                assert all(q[3] is None for q in qs[:DELAYS[rule]])
            else:
                assert all(q[3] is None for q in qs)
            if focal:
                assert active and focal[0][1]==prefix
    return counts


def main(root, out):
    rows=[]
    for family,fits in FITS.items():
        for fit in fits:
            receipt = json.loads((root/str(fit)/'complete.json').read_bytes())
            assert receipt['actor']==fit and receipt['suite']=='full' and not receipt['smoke']
            for prior in SWAPS:
                for stream in (301,302):
                    for rule,c in summarize(root,prior,fit,stream).items():
                        rows.append(dict(family=family,fit=fit,prior=prior,stream=stream,rule=rule,**c))
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows),'acquisition runs:',out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('results/formal/full'))
    p.add_argument('--out',type=Path,default=Path('analysis/prefix.csv'))
    args=p.parse_args()
    main(args.root,args.out)
