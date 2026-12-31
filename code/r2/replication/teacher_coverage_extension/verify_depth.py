"""Independent frozen-outcome check for the four additional ABCDE BC fits.

Run after reduce_bc.py, with the same --root and --out. Only standard library
modules are needed. The acquisition audits remain in the original reducer.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path


FITS = tuple(range(29001103, 29001107))
STREAMS = (301, 302)
SWAPS = dict(P1='AB', P2='BC', CD='CD', DE='DE')
ARMS = ('O', 'F', 'N', 'ES', 'G', 'Delay2', 'Delay3')
PAIRS = (('G', 'ES'), ('Delay2', 'G'), ('Delay3', 'G'),
         ('Delay2', 'ES'), ('Delay3', 'ES'), ('O', 'F'))
GOALS = 'ABCDE'
FIT_SCALE = len(STREAMS) * 100 * len(GOALS)
# Five_target_records.zip: canonical JSON of formal/full/29001101/bank.json
# (identical to 29001102); includes the actual admitted starts and prefixes.
BANK = 'b56a50369a5772f3078116c809b4e2923b07946e30e44b787fbef192bebb8d4e'


def read(path):
    return json.loads(path.read_bytes())


def require(ok, where):
    if not ok:
        raise ValueError(f'Inconsistent frozen results: {where}')


def depth(arm, where):
    hits = arm['first_hit_steps']
    n = arm['step_count']
    require(set(hits) == set(GOALS) and len(arm['actions']) == n and 0 < n <= 10000, where)
    require(not arm['challenges'] and not arm['updates'] and arm['optimizer_steps'] == 0, where)
    reached = [t for t in GOALS if hits[t] is not None]
    times = [hits[t] for t in reached]
    k = len(times)
    require(reached == list(GOALS[:k]), where)
    require(all(0 < t <= n for t in times) and times == sorted(times), where)
    require(arm['canonical_prefix_depth'] == k and arm['R'] == k / 5, where)
    require(arm['final_achievements'] == {t: hits[t] is not None for t in GOALS}, where)
    return k


def repairs(graph, prior):
    # With reciprocal counts a two-target mask recovers its forward edge
    # exactly. Agreement on every such mask is equivalent to all 31 masks:
    # if all edges are canonical, the earliest unfinished goal is unique.
    alpha, beta = graph['alpha'], graph['beta']
    require(len(alpha) == len(beta) == 25, prior)
    margins = {}
    for i, j in combinations(range(5), 2):
        x, y = 5*i+j, 5*j+i
        require(alpha[x] == beta[y] and alpha[y] == beta[x], (prior, i, j))
        margins[GOALS[i] + GOALS[j]] = alpha[x] - beta[x]
    focal = margins[SWAPS[prior]]
    return dict(full31=int(all(v > 0 for v in margins.values())),
                direction_full=int(focal > 0), direction_partial=int(focal == 0),
                direction_reversed=int(focal < 0))


def verify_fit(folder, fit):
    done = read(folder / 'complete.json')
    contexts = [[p, s] for p in SWAPS for s in STREAMS]
    require(done['contexts'] == contexts and done['acquisition'] == 40 and
            done['evaluation'] == 100, folder)
    settings = read(folder / 'protocol.json')
    for meta in (done, settings):
        require(meta['actor'] == fit and meta['suite'] == 'full' and not meta['smoke'], folder)
    require(settings['width'] == 32 and settings['torch'] == '2.13.0+cu130' and
            '4080 Laptop' in settings['device'] and settings['horizon'] == 10000
            and settings['window'] == 1000, folder)
    model = read(folder / 'model.json')
    require(model['actor'] == fit and model['role'] == 'canonical_fullmap_teacher_BC4000', folder)
    bank = read(folder / 'bank.json')
    canonical = json.dumps(bank, sort_keys=True, separators=(',', ':')).encode()
    require(sha256(canonical).hexdigest() == BANK, folder / 'bank.json')
    records, pairs = {}, {}
    for s in STREAMS:
        reference = {}
        for p in SWAPS:
            name = f'{p}_{s}'
            base = folder / name
            frozen = read(base / 'freeze.json')
            graphs, hist = frozen['graphs'], frozen['history']
            require(set(graphs) == set(hist) == set(ARMS), base)
            metrics = {a: repairs(graphs[a], p) for a in ARMS}
            require(metrics['O']['full31'] and metrics['F']['direction_reversed'], base)
            counts = {a: Counter() for a in ARMS}
            paired = {(a, b): Counter() for a, b in PAIRS}
            for i, entry in enumerate(bank[name]['eval'], 1):
                world = entry['world']
                path = base / f'eval_{world}.json'
                row = read(path)
                require(row['identity'] == [p, fit, s, world] and row['phase'] == 'eval'
                        and row['ordinal'] == i and row['start_digest'] == entry['digest'], path)
                require(row['before'] == row['after'] == graphs and
                        row['previous_history'] == row['history'] == hist, path)
                arms = row['arms']
                require(set(arms) == set(ARMS), path)
                if p == 'P2':
                    reference[world] = arms['O']
                elif p in ('CD', 'DE'):
                    require(arms['O'] == reference[world], (path, 'shared O'))
                levels = {a: depth(arms[a], (path, a)) for a in ARMS}
                for a, k in levels.items():
                    counts[a].update(maps=1, depth_sum=k, C=int(k >= 3), D=int(k >= 4), E=int(k == 5))
                for (a, b), tally in paired.items():
                    d = levels[a] - levels[b]
                    tally.update(depth_delta=d, wins=int(d > 0), losses=int(d < 0), ties=int(d == 0))
            for a in ARMS:
                require(counts[a]['maps'] == 100, (base, a))
                records[p, s, a] = dict(**counts[a], **metrics[a])
            for (a, b), tally in paired.items():
                require(tally['depth_delta'] == counts[a]['depth_sum'] - counts[b]['depth_sum'], base)
                for field in ('full31', 'direction_partial'):
                    delta = metrics[a][field] - metrics[b][field]
                    tally[field + '_delta'] = delta
                    tally[field + '_left_only'] = int(delta > 0)
                    tally[field + '_right_only'] = int(delta < 0)
                pairs[p, s, a + '-' + b] = dict(tally)
    return records, pairs, model['sha256'], settings['scripts']


def interval(nums, denominator):
    """Linear 2.5/97.5 percentiles of all 256 ordered whole-fit resamples."""
    require(len(nums) == 4, 'fit count')
    draws = sorted(sum(sample) for sample in product(nums, repeat=4))
    def quantile(p):
        i, rem = divmod(255 * p, 40)
        return ((40-rem)*draws[i] + rem*draws[i+1]) / (40 * 4 * denominator)
    return [quantile(1), quantile(39)]


def combine(rows):
    # Counter addition would silently drop negative deltas.
    return {k: sum(r[k] for r in rows) for k in rows[0]}


def summarize(results):
    fits = list(results)
    weights = {fit: results[fit][2] for fit in fits}
    scripts = results[fits[0]][3]
    require(len(set(weights.values())) == len(fits), 'reused model export')
    require(all(results[fit][3] == scripts for fit in fits), 'mixed evaluation scripts')
    report = dict(fits=fits, streams=STREAMS, bank_sha256=BANK,
                  model_sha256=weights, scripts=scripts, shared_O_maps_per_fit=200,
                  graph_count_per_arm=len(fits)*len(STREAMS), priors={})
    fit_rows, pair_rows = [], []
    for p in SWAPS:
        block = dict(arms={}, contrasts={})
        report['priors'][p] = block
        for arm in ARMS:
            rows = []
            for fit in fits:
                row = combine([results[fit][0][p, s, arm] for s in STREAMS])
                rows.append(row)
                fit_rows.append(dict(prior=p, fit=fit, arm=arm, **row, R=row['depth_sum']/FIT_SCALE))
            total = combine(rows)
            total['R'] = total['depth_sum'] / (FIT_SCALE * len(fits))
            block['arms'][arm] = total
        for a, b in PAIRS:
            name = a + '-' + b
            rows = []
            for fit in fits:
                streams = {s: results[fit][1][p, s, name] for s in STREAMS}
                row = combine(list(streams.values()))
                rows.append(row)
                pair_rows.append(dict(prior=p, fit=fit, contrast=name, **row,
                                      delta_R=row['depth_delta']/FIT_SCALE,
                                      **{f'depth_delta_{s}': r['depth_delta']
                                         for s, r in streams.items()}))
            total = combine(rows)
            nums = [r['depth_delta'] for r in rows]
            total.update(delta_R=sum(nums)/(FIT_SCALE * len(fits)),
                         by_fit=[v/FIT_SCALE for v in nums],
                         positive_fits=sum(v > 0 for v in nums),
                         negative_fits=sum(v < 0 for v in nums),
                         tied_fits=nums.count(0))
            if len(fits) == 4:
                total['delta_R_interval'] = interval(nums, FIT_SCALE)
                for field in ('full31', 'direction_partial'):
                    counts = [r[field + '_delta'] for r in rows]
                    total[field + '_rate_delta'] = sum(counts)/(len(fits)*len(STREAMS))
                    total[field + '_rate_delta_interval'] = interval(counts, len(STREAMS))
            block['contrasts'][name] = total
    return report, fit_rows, pair_rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, required=True, help='Results directory containing formal/full')
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    root = args.root / 'formal' / 'full'
    results = {f: verify_fit(root / str(f), f) for f in FITS}
    report, arms, pairs = summarize(results)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('fits', arms), ('pairs', pairs)]:
        with (args.out / f'depth_BC4_{name}.csv').open('w', encoding='utf8', newline='') as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.out / 'depth_BC4.json').write_text(
        json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')
    for p, block in report['priors'].items():
        print(p, 'G - ES:', block['contrasts']['G-ES']['by_fit'], 'O:', block['arms']['O'])


if __name__ == '__main__':
    main()
