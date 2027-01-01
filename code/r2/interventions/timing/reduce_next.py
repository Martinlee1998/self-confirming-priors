"""Summarize the single ordinary request after a successful B against C probe."""
from itertools import accumulate
from pathlib import Path
import argparse
import json
import sys
import csv
from statistics import fmean
from zipfile import ZipFile

from run_next import PPO, BC, STREAMS, SCHEMA, LANES, ARMS, Reference, check_replay
from reduce_timing import paired, read


def ordered(arm):
    h = arm['first_hit_steps']
    return int(h['B'] is not None and h['C'] is not None and h['B'] < h['C'])


def compare(row, arm):
    from compare_panels import prepared
    alt = arm + '_next'
    for k in ('previous_history', 'before'):
        assert row[k][arm] == row[k][alt]
    for k in (arm, alt):
        prepared(row, k)
    a, b = (row['arms'][k] for k in (arm,alt))
    d, e = a['decisions'], b['decisions']
    idx = [i for i,q in enumerate(d) if i > 0 and d[i-1][2:] == ['B','B|C']
           and q[1][1:3] == '10']
    assert len(idx) <= 1
    assert idx == [i for i,u in enumerate(b['query_audit']) if u['reason'] == 'one_ordinary_after_B']
    rec = dict(reached=int(bool(idx)), changed=0, next_C=0, alt_C=0,
               order=ordered(a), alt_order=ordered(b))
    if idx:
        j, = idx
        t, mask = d[j][:2]
        assert d[:j] == e[:j] and e[j][:2] == [t,mask]
        assert a['actions'][:t] == b['actions'][:t]
        assert a['first_hit_steps']['B'] == b['first_hit_steps']['B'] == t
        assert a['query_audit'][:j] == b['query_audit'][:j]
        u, v = a['query_audit'][j], b['query_audit'][j]
        for key in ('support','ordinary_u','challenge_u'):
            assert u[key] == v[key]
        target = next(c for c,p in zip('ABCDE',accumulate(v['support'])) if p > v['ordinary_u'])
        assert e[j][2:] == [target, None]
        rec.update(changed=int(d[j][2] != target), next_C=int(d[j][2]=='C'), alt_C=int(target=='C'))
    else:
        assert a == b and row['after'][arm] == row['after'][alt] and row['history'][arm] == row['history'][alt]
    delta = rec['alt_order'] - rec['order']
    rec.update(gain=int(delta > 0), loss=int(delta < 0),
               order_reached=rec['order']*rec['reached'], alt_order_reached=rec['alt_order']*rec['reached'])
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('records','root','five','out'):
        parser.add_argument('--'+k, type=Path, required=True)
    parser.add_argument('--family',choices=('PPO','BC'),required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Do not use optimized mode.')
    sys.path.insert(0,str(args.five.resolve(strict=True)))
    fits = PPO if args.family == 'PPO' else BC
    table = []
    with ZipFile(args.records) as archive:
        for fit in fits:
            src = Reference(archive,fit)
            root = args.root/'formal'/'next'/str(fit)
            assert read(root/'complete.json') == dict(actor=fit,worlds=80,lanes=320)
            p = read(root/'protocol.json')
            assert p['schema']==SCHEMA and p['actor']==fit and p['width']==32
            assert all(p['model'][k]==src.metadata[k] for k in ('actor','role','sha256'))
            for s in STREAMS:
                for index in range(1,41):
                    entry, old = src.fetch('P2',s,'acq',index)
                    row = read(root/f'P2_{s}'/f"acq_{entry['world']}.json")
                    assert row['schema']==SCHEMA and set(row['arms']) == set(LANES)
                    check_replay(row,old,ARMS)
                    for name in ARMS:
                        table.append(dict(fit=fit,stream=s,world=entry['world'],ordinal=index,
                                          history=name,**compare(row,name)))
    summary = {}
    for arm in ARMS:
        cells = [r for r in table if r['history']==arm]
        assert len(cells) == 320
        totals = {key:sum(r[key] for r in cells) for key in list(cells[0])[5:]}
        effect = paired([fmean(sum(r['gain']-r['loss'] for r in cells
                         if r['fit']==fit and r['stream']==s) for s in STREAMS) for fit in fits])
        summary[arm] = dict(worlds=len(cells),counts=totals,change_per_40=effect)
    args.out.mkdir(parents=True,exist_ok=True)
    stem = args.out / ('next_'+args.family)
    stem.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    with stem.with_suffix('.csv').open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    print(summary)


if __name__ == '__main__':
    main()
