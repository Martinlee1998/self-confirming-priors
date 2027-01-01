"""Reconstruct both scheduler channels and compare whole-fit outcomes."""
import argparse
from collections import Counter
import csv
import gzip
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from channels22 import ARMS, BANKS, CHANNELS, FITS, FP, maps_for

# Order: EE, ER, RE, RR; eligibility first. Not the opening-switch labels.
assert [''.join(CHANNELS[a]) for a in ARMS] == ['EE','ER','RE','RR']
CONTRASTS = {
    'total': (1, 0, 0, -1),
    'eligibility_only': (0, 1, 0, -1),
    'ranking_only': (0, 0, 1, -1),
    'interaction': (1, -1, -1, 1),
    'eligibility_given_E_ranking': (1, 0, -1, 0),
    'ranking_given_E_eligibility': (1, -1, 0, 0)
}
REPLAY_FIELDS = FP + (
    'seed','stream','ordinal','native_steps','actions','native_return',
    'first_hit_steps','coverage','stop_reason','decisions','graph_start','graph_end'
)


def graphs_for(cfg, stream):
    names = cfg['targets']
    assert len(set(names)) == len(names) == 22
    graphs = cfg['graphs'][str(stream)]
    result = {}
    for tag in 'ER':
        a, b = (graphs[tag][field] for field in ('alpha', 'beta'))
        assert len(a) == len(b) == 22*22
        prob = {(x,y): a[k]/(a[k]+b[k])
                for k,(x,y) in enumerate(product(names, repeat=2)) if x != y}
        incoming = {y:{x for x in names if x != y and prob[x,y] > .5} for y in names}
        result[tag] = incoming, prob
    assert all(result['R'][0][t] <= result['E'][0][t] for t in names)
    return result


def reconstruct(names, matrices, x, y, left):
    """Eligible support from X; delete each candidate and recount roots in Y."""
    lock, probs = matrices[x]
    rank, _ = matrices[y]
    candidates = [t for t in names if t in left and not lock[t] & left]
    if not candidates:
        costs = {t:sum(probs[u,t] for u in names if u in left and u != t) for t in left}
        m = min(costs.values())
        winners = [t for t in names if t in left and math.isclose(costs[t], m, abs_tol=1e-12)]
        return winners, winners, {}, True

    def roots(unfinished):
        return {t for t in unfinished if not rank[t] & unfinished}

    current = roots(left)
    scores = {t:len(roots(left-{t}) - current) for t in candidates}
    winners = [t for t in candidates if scores[t] == max(scores.values())]
    return candidates, winners, scores, False


def check_record(r, cfg, matrices):
    x, y = CHANNELS[r['arm']]
    names = cfg['targets']
    expected = cfg['graphs'][str(r['stream'])][x]
    assert r['graph_start'] == r['graph_end'] == expected
    assert r['phase'] == 'evaluation' and not r['paired_commits']
    assert not r['witnesses'] and not r['ES_pair_credits']
    n, hits, ds = r['native_steps'], r['first_hit_steps'], r['decisions']
    assert len(r['actions']) == n and 0 < n <= 1024
    assert set(hits) <= set(names) and r['coverage'] == len(hits)
    assert all(0 < v <= n for v in hits.values()) and 0 < len(ds) <= 24
    draws = np.random.default_rng([r['seed'], r['stream'], 0, 41101999]).random(24)
    pos = 0
    blocked = fallback = 0
    for u,d in zip(draws, ds):
        assert d['start_step'] == pos and 0 < d['end_step'] - pos <= 192
        assert d['mask'] == {t:hits.get(t,1025) <= pos for t in names}
        assert not d['probe'] and not d['candidates'] and d['target_uniform'] == u
        left = {t for t in names if hits.get(t,1025) > pos}
        support, winners, scores, fb = reconstruct(names, matrices, x, y, left)
        assert d['ordinary_support'] == support and d['fallback'] == fb
        assert d['eligible_max'] == winners and d['new_unlocks'] == scores
        target = winners[min(int(u*len(winners)),len(winners)-1)]
        assert d['target'] == target
        pos = d['end_step']
        assert d['target_hit'] == (hits.get(target) == pos)
        fallback += int(fb)
        blocked += int(not fb and bool(matrices[y][0][target] & left))
    assert pos == n
    return fallback, blocked


def rows_for(home, bank):
    for p in sorted(home.glob(bank + '_*.jsonl.gz')):
        with gzip.open(p, 'rt', encoding='utf8') as handle:
            for line in handle:
                yield json.loads(line)


def verify_bank(home, bank, cfg, matrices, old):
    seeds = maps_for(cfg, bank)
    records = {}
    counts = {}
    for r in rows_for(home, bank):
        key = r['stream'], r['ordinal'], r['arm']
        assert key not in records and seeds[key[1]-1] == r['seed']
        counts[key] = check_record(r, cfg, matrices[r['stream']])
        records[key] = r
    assert set(records) == set(product(range(4),range(1,65),ARMS))

    if bank != 'confirmation':
        seen = set()
        for prev in rows_for(old, bank):
            if prev['arm'] not in ('EE','RR'):
                continue
            a = 'lock_' + prev['arm'][0] + '_rank_' + prev['arm'][1]
            k = prev['stream'], prev['ordinal'], a
            assert k not in seen
            seen.add(k)
            diff = [f for f in REPLAY_FIELDS if records[k][f] != prev[f]]
            assert not diff, ('control differs',cfg['fit'],bank,k,diff)
        assert len(seen) == 512
    return records, counts


def verify_pairing(group):
    assert len({tuple(r[t] for t in FP) for r in group.values()}) == 1
    seen = {}
    shared = 0
    for r in group.values():
        path = ()
        for d in r['decisions']:
            path += (d['target'],)
            i, j = d['start_step'], d['end_step']
            hits = sorted((t,s) for t,s in r['first_hit_steps'].items() if i<s<=j)
            segment = i, j, r['actions'][i:j], hits, d['reason']
            if path in seen:
                assert seen[path] == segment, ('prefix fork',r['seed'],r['stream'],path)
                shared += 1
            seen[path] = segment
    return shared


def panel(fit, bank, records, counts, results):
    shared = 0
    for s,i in product(range(4),range(1,65)):
        group = {a:records[s,i,a] for a in ARMS}
        shared += verify_pairing(group)
        ref = [d['target'] for d in group[ARMS[-1]]['decisions']]
        for a,r in group.items():
            ds = [d['target'] for d in r['decisions']]
            hits = r['first_hit_steps']
            fallback, blocked = counts[s,i,a]
            results.append(dict(bank=bank,fit=fit,stream=s,seed=r['seed'],arm=a,
                                coverage=r['coverage'],placement=int('place_stone' in hits),
                                plant=int('place_plant' in hits),sapling=int(ds[0]=='collect_sapling'),
                                changed_first=int(ds[0]!=ref[0]),changed_path=int(ds!=ref),
                                requests=len(ds),fallback=fallback,blocked_in_rank_nonfallback=blocked))
    return shared


def summarize(rows,fits):
    draws = np.asarray(list(product(range(len(fits)),repeat=len(fits))))
    def effect(x):
        bounds = np.quantile(x[draws].mean(axis=1), [.025,.975])
        return dict(by_fit=x.tolist(),mean=float(x.mean()),interval=bounds.tolist())
    result = {}
    for bank in BANKS:
        relevant = [r for r in rows if r['bank']==bank]
        assert len(relevant)==len(fits)*1024
        counts = {a:Counter() for a in ARMS}
        cells = Counter()
        for r in relevant:
            counts[r['arm']].update({k:v for k,v in r.items()
                                     if k not in ('bank','fit','stream','seed','arm')})
            cells[r['fit'],r['arm']] += r['coverage']
        matrix = np.asarray([[cells[f,a] for a in ARMS] for f in fits])/256
        effects = {name:effect(matrix @ coef) for name,coef in CONTRASTS.items()}
        assert effects['total']['mean'] == sum(effects[k]['mean'] for k in
                                            ('eligibility_only','ranking_only','interaction'))
        result[bank] = dict(counts=counts,effects=effects,
                            coverage={a:effect(matrix[:,j]) for j,a in enumerate(ARMS)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','root','reference','out'):
        parser.add_argument('--'+k, required=True, type=Path)
    parser.add_argument('--check-fit',type=int,choices=FITS)
    a = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O')
    fits = (a.check_fit,) if a.check_fit else FITS
    results = []
    shared = verified = 0
    scripts = set()
    for fit in fits:
        cfg = json.loads((a.inputs/f'{fit}.json').read_bytes())
        home = a.root/str(fit)
        meta = json.loads((home/'contract.json').read_bytes())
        previous = a.reference/str(fit)
        ref = json.loads((previous/'contract.json').read_bytes())
        assert cfg['fit'] == meta['fit'] == ref['fit'] == fit
        assert cfg['checkpoint'] == meta['checkpoint'] == ref['checkpoint']
        assert meta['width'] == ref['width'] == 32 and not meta['smoke'] and not ref['smoke']
        assert meta['banks'] == BANKS and meta['arms'] == list(ARMS)
        scripts.add(meta['channels_code'])
        assert len(scripts) == 1
        matrices = {s:graphs_for(cfg,s) for s in range(4)}
        for bank in BANKS:
            records, counts = verify_bank(home, bank, cfg, matrices, previous)
            shared += panel(fit,bank,records,counts,results)
            if bank != 'confirmation':
                verified += 512
            print(fit, bank, 'verified', len(records), flush=True)
    if a.check_fit:
        return
    stats = summarize(results, fits)
    assert verified==4096 and len(results)==12288
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'episodes.csv').open('w',encoding='utf8',newline='') as f:
        cw = csv.DictWriter(f,list(results[0]),lineterminator='\n')
        cw.writeheader()
        cw.writerows(results)
    packet = dict(fits=fits,shared_prefixes=shared,archived_controls=verified,**stats)
    (a.out/'effects.json').write_text(json.dumps(packet,indent=2)+'\n',encoding='utf8')
    for b,z in stats.items():
        print(b,{k:v['mean'] for k,v in z['effects'].items()})


if __name__=='__main__':
    main()
