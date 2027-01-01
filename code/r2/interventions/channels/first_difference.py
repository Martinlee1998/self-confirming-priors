"""Locate the first changed request with learned eligibility held fixed."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from itertools import product

BANKS = dict(original=42140000, fresh=42611000, confirmation=42711000)
FITS = tuple(range(42110001,42110005))


def compare(x, y):
    """EE vs ER. The action prefixes must agree before the first changed request."""
    assert x['graph_start'] == x['graph_end'] == y['graph_start'] == y['graph_end']
    assert all(x[k] == y[k] for k in ('seed','stream','reset_rgb_sha256','reset_state_sha256',
                                     'decision_uniform_sha256','primitive_uniform_sha256'))
    ds, dt = x['decisions'], y['decisions']
    assert ds and dt
    for i,(a,b) in enumerate(zip(ds,dt),1):
        step = a['start_step']
        assert b['start_step'] == step and x['actions'][:step] == y['actions'][:step]
        assert all(a[k]==b[k] for k in ('mask','ordinary_support','target_uniform'))
        if a['target'] != b['target']:
            return dict(at=i, to=a['target'], previous=b['target'], opening=ds[0]['target'],
                        sole_best=(a['eligible_max']==[a['target']]),
                        tied_before=(a['target'] in b['eligible_max'] and len(b['eligible_max'])>1),
                        score_before=b['new_unlocks'].get(a['target']),
                        score_after=a['new_unlocks'].get(a['target']))
        assert a['end_step']==b['end_step']
    assert len(ds)==len(dt) and x['actions']==y['actions']
    return dict(at=0)


def pairs(home, bank, base):
    found=set()
    for file in sorted(home.glob(bank+'_*.jsonl.gz')):
        group={}
        with gzip.open(file,'rt',encoding='utf8') as f:
            for line in f:
                r=json.loads(line)
                if r['arm'] not in ('lock_E_rank_E','lock_E_rank_R'):
                    continue
                key = (r['seed'],r['stream'])
                arm=r['arm'][-1]
                assert arm not in group.setdefault(key,{})
                group[key][arm]=r
        for key,pair in group.items():
            assert key not in found
            found.add(key)
            yield compare(pair['E'],pair['R'])
    assert found==set(product(range(base,base+64),range(4)))


def summarize(records):
    return {'episodes':len(records),
            'first_difference_or_zero':dict(Counter(r['at'] for r in records)),
            'new_second_request':dict(Counter(r['to'] for r in records if r['at']==2)),
            'planting_as_sole_best_after_sapling':sum(1 for r in records
                if r['at']==2 and r['opening']=='collect_sapling' and r['to']=='place_plant'
                and r['sole_best'] and r['tied_before'] and r['score_before']==0
                and r['score_after']>0)}


def main(root):
    results={}
    for bank,base in BANKS.items():
        by_fit={fit:list(pairs(root/str(fit),bank,base)) for fit in FITS}
        results[bank]={'by_fit':{str(k):summarize(v) for k,v in by_fit.items()},
                       'all':summarize(sum(by_fit.values(),[]))}
    return results


if __name__=='__main__':
    if not __debug__:raise SystemExit('Run with assertions enabled.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    output=json.dumps(main(args.root),indent=2)
    if args.out is None:
        print(output)
    else:
        args.out.parent.mkdir(exist_ok=True,parents=True)
        args.out.write_text(output+'\n',encoding='utf8')
