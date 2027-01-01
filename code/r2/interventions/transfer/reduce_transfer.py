"""Paired transfer analysis: eight recipient paths, conditional on donated graphs."""
import argparse
import csv
from functools import lru_cache
import gzip
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

# The independent root recount is shared with the eligibility/ranking experiment.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'channels'))
from reduce_channels import FP, graphs_for, reconstruct, verify_pairing

STAGES = (4000, 20000)
FITS = tuple(range(42110005, 42110013))
DONORS = tuple(range(42110001, 42110005))
FIRST = 42811000
STREAMS = range(4)
N_MAPS = 64
CELL_SIZE = len(STREAMS) * N_MAPS
RULES = {
    'lock_E_rank_E': 'EE', 'lock_E_rank_R': 'ER',
    'lock_R_rank_E': 'RE', 'lock_R_rank_R': 'RR',
    'lock_E_uniform': 'EU', 'lock_R_uniform': 'RU',
}
ARMS = tuple(RULES.values())

# Order EE, ER, RE, RR, EU, RU. Same donor, stream, map and recipient.
CONTRASTS = {
    'lookahead': (1, 0, 0, -1, 0, 0),
    'uniform': (0, 0, 0, 0, 1, -1),
    'lookahead_minus_uniform': (1, 0, 0, -1, -1, 1),
    'eligibility_only': (0, 1, 0, -1, 0, 0),
    'ranking_only': (0, 0, 1, -1, 0, 0),
    'interaction': (1, -1, -1, 1, 0, 0),
    'eligibility_given_E_ranking': (1, 0, -1, 0, 0, 0),
    'ranking_given_E_eligibility': (1, -1, 0, 0, 0, 0),
    'lookahead_gain_E': (1, 0, 0, 0, -1, 0),
    'lookahead_gain_R': (0, 0, 0, 1, 0, -1),
}


def read(path):
    return json.loads(path.read_bytes())


def contract(home, stage, fit, donor):
    meta, done = (read(home / n) for n in ('contract.json', 'complete.json'))
    for record in (meta, done):
        assert (record['stage'], record['fit'], record['donor']) == (stage, fit, donor), home
    assert done['confirmation'] == CELL_SIZE * len(ARMS), home
    assert meta['width'] == 32 and meta['smoke'] is False
    assert meta['banks'] == {'confirmation': FIRST}
    assert len(meta['arms']) == len(RULES) and set(meta['arms']) == set(RULES)
    assert meta['checkpoint']
    return meta


def records(home, meta):
    files = [home / f'confirmation_{i:02d}.jsonl.gz' for i in range(0, N_MAPS, 6)]
    assert set(home.glob('confirmation_*.jsonl.gz')) == set(files), home
    for i, file in zip(range(0, N_MAPS, 6), files, strict=True):
        keys = product(range(i, min(i+6, N_MAPS)), STREAMS, meta['arms'])
        with gzip.open(file,'rt',encoding='utf8') as f:
            for (k, s, arm), line in zip(keys, f, strict=True):
                r = json.loads(line)
                assert (r['seed'], r['ordinal'], r['stream'], r['arm']) == (FIRST+k, k+1, s, arm), file
                assert all(r.get(field,meta[field]) == meta[field] for field in ('stage','fit','donor'))
                yield r


def checker(configs):
    names = configs[DONORS[0]]['targets']
    assert all(cfg['fit'] == donor and cfg['targets'] == names for donor,cfg in configs.items())
    matrices = {(d,s):graphs_for(configs[d],s) for d,s in product(DONORS, STREAMS)}

    @lru_cache(maxsize=32768)
    def choices(donor, s, code, left):
        x, y = code
        # Uniform uses the ordinary support, including the fallback if appropriate.
        support, best, scores, fb = reconstruct(names,matrices[donor,s],x,x if y=='U' else y,left)
        if y == 'U':
            return support, support, {}, fb
        return support, best, scores, fb

    draws = {(s,k):np.random.default_rng([FIRST+k,s,0,41101999]).random(24)
             for s,k in product(STREAMS, range(N_MAPS))}
    fingerprints = {}

    def check(donor, r):
        s, k = r['stream'], r['ordinal']-1
        code = RULES[r['arm']]
        fp = tuple(r[t] for t in FP)
        assert fingerprints.setdefault((s,k),fp) == fp, (donor,s,k)
        assert r['graph_start'] == r['graph_end'] == configs[donor]['graphs'][str(s)][code[0]]
        assert r['phase']=='evaluation' and not (r['paired_commits'] or r['witnesses'] or r['ES_pair_credits'])
        n, hits, ds = r['native_steps'], r['first_hit_steps'], r['decisions']
        assert len(r['actions']) == n and 0 < n <= 1024 and 0 < len(ds) <= 24
        assert set(hits) <= set(names) and len(hits) == r['coverage']
        assert all(0 < v <= n for v in hits.values())
        pos = 0
        for u, step in zip(draws[s,k], ds):
            assert step['target_uniform'] == u and not (step['probe'] or step['candidates'])
            assert step['start_step'] == pos and 0 < step['end_step'] - pos <= 192
            assert step['mask'] == {t:hits.get(t,1025) <= pos for t in names}
            left = frozenset(t for t in names if hits.get(t,1025)>pos)
            support, best, scores, fb = choices(donor, s, code, left)
            assert (step['ordinary_support'], step['eligible_max'], step['new_unlocks'],
                    step['fallback']) == (support, best, scores, fb)
            assert step['target'] == best[min(int(u*len(best)),len(best)-1)]
            pos = step['end_step']
            assert step['target_hit'] == (hits.get(step['target']) == pos)
        assert pos == n

    return check


def read_panel(root, stage, fit, check):
    homes = {d:root / str(stage) / str(fit) / str(d) for d in DONORS}
    meta = {d:contract(homes[d],stage,fit,d) for d in DONORS}
    checkpoints = {m['checkpoint'] for m in meta.values()}
    assert len(checkpoints)==1, ('changed recipient across graph donors',stage,fit)
    cells = {(d,a):dict(stage=stage,fit=fit,donor=d,arm=a,n=0,coverage_sum=0,
                         placement_hits=0,sapling_openings=0) for d,a in product(DONORS,ARMS)}
    # Compare shared action prefixes across all 24 donor/rule combinations,
    # never across recipients or stages with different weights.
    sources = {d:records(homes[d],meta[d]) for d in DONORS}
    shared = 0
    for k, s in product(range(N_MAPS), STREAMS):
        group = {}
        for d, source in sources.items():
            for _ in ARMS:
                r = next(source)
                a = RULES[r['arm']]
                assert r['seed']==FIRST+k and r['stream']==s and (d,a) not in group
                check(d,r)
                group[d,a] = r
                cell = cells[d,a]
                cell['n'] += 1
                cell['coverage_sum'] += r['coverage']
                cell['placement_hits'] += int('place_stone' in r['first_hit_steps'])
                cell['sapling_openings'] += int(r['decisions'][0]['target']=='collect_sapling')
        shared += verify_pairing(group)
    assert all(next(source,None) is None for source in sources.values())
    assert all(r['n']==CELL_SIZE for r in cells.values())
    return list(cells.values()), shared, checkpoints.pop()


def summarize(cells):
    """Return paired coverage contrasts and raw secondary counts, with no partial panels."""
    lookup = {}
    for r in cells:
        key = r['stage'], r['fit'], r['donor'], r['arm']
        assert key not in lookup and r['n']==CELL_SIZE, key
        assert 0 <= r['coverage_sum'] <= 22*CELL_SIZE
        assert 0 <= r['placement_hits'] <= CELL_SIZE and 0 <= r['sapling_openings'] <= CELL_SIZE
        lookup[key] = r
    order = list(product(STAGES,FITS,DONORS,ARMS))
    assert set(order) == set(lookup), 'Incomplete or unexpected cells'
    shape = len(STAGES),len(FITS),len(DONORS),len(ARMS)
    coverage = np.array([lookup[k]['coverage_sum'] for k in order]).reshape(shape)/CELL_SIZE
    # Every draw picks eight complete trajectories; the two checkpoints stay paired.
    draws = np.random.default_rng(20270101).integers(len(FITS),size=(100000,len(FITS)))

    def estimate(x):
        assert x.shape == (len(FITS),len(DONORS))
        recipients = x.mean(axis=1)
        source_means = x.mean(axis=0)
        bounds = np.quantile(recipients[draws].mean(axis=1),[.025,.975],method='linear')
        return dict(mean=float(recipients.mean()),interval=bounds.tolist(),
                    by_fit=dict(zip(FITS,recipients.tolist())),
                    by_donor=dict(zip(DONORS,source_means.tolist())),
                    positive=int(sum(recipients>0)),negative=int(sum(recipients<0)),
                    tied=int(sum(recipients==0)))

    def contrasts(v):
        delta = {name:v @ weights for name,weights in CONTRASTS.items()}
        # All denominators are powers of two, so these identities are exact.
        assert np.array_equal(delta['lookahead'], delta['eligibility_only']+
                              delta['ranking_only']+delta['interaction'])
        assert np.array_equal(delta['lookahead_minus_uniform'],
                              delta['lookahead_gain_E']-delta['lookahead_gain_R'])
        return dict(coverage={a:estimate(v[:,:,i]) for i,a in enumerate(ARMS)},
                    effects={k:estimate(x) for k,x in delta.items()})

    out = dict(fits=FITS, donors=DONORS, maps=[FIRST,FIRST+N_MAPS-1], streams=list(STREAMS),
               arms=RULES, primary='20000: lookahead (EE - RR)', unit='recipient training path',
               resamples=100000, bootstrap_seed=20270101, interval='95% linear percentiles',
               pairing='Same controllers across stages; graphs and maps fixed.',
               episodes=sum(r['n'] for r in cells))
    for i,stage in enumerate(STAGES):
        stage_stats = contrasts(coverage[i])
        stage_stats['counts'] = {
            a:{field:sum(lookup[stage,fit,donor,a][field] for fit,donor in product(FITS,DONORS))
               for field in ('n','placement_hits','sapling_openings')}
            for a in ARMS}
        out[str(stage)] = stage_stats
    out['change_20000_minus_4000'] = contrasts(coverage[1] - coverage[0])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check-fit',type=int,choices=FITS)
    parser.add_argument('--stage',type=int,choices=STAGES)
    a = parser.parse_args()
    if not __debug__:
        parser.error('Run with assertions enabled')
    if bool(a.check_fit) != bool(a.stage):
        parser.error('Supply --check-fit and --stage together')
    if not a.check_fit and a.out is None:
        parser.error('Supply --out to write the complete analysis')
    check = checker({d:read(a.inputs/f'{d}.json') for d in DONORS})
    jobs = [(a.stage,a.check_fit)] if a.check_fit else product(STAGES,FITS)
    rows, checkpoints, shared = [],set(),0
    for stage, fit in jobs:
        cells, count, checkpoint = read_panel(a.root,stage,fit,check)
        assert checkpoint not in checkpoints, ('repeated weights',stage,fit)
        checkpoints.add(checkpoint)
        rows.extend(cells)
        shared += count
        print(stage,fit,'paired episodes verified:',sum(c['n'] for c in cells),flush=True)
    if a.check_fit:
        return
    summary = summarize(rows)
    summary['matched_prefixes'] = shared
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/'cells.csv').open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (a.out/'effects.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf8')
    for stage in ('20000','4000','change_20000_minus_4000'):
        p = summary[stage]['effects']['lookahead']
        print(stage,'EE - RR',p['mean'],p['interval'])


if __name__ == '__main__':
    main()
