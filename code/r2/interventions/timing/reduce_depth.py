"""Reduce matched onset and cap comparisons for DE on streams 851/852.

The Delay3 controls repeat the earlier confirmation runs. Differences are
reported by world, never used to select runs or replace observations.
"""
import argparse
from collections import Counter
import csv
from itertools import accumulate, product
import json
from pathlib import Path
from statistics import fmean
import sys

from reduce_confirm import GROUPS, STREAMS, SIZES, check_bank, check_fit
from reduce_timing import acquisition, paired, read, same_prefix

DELAYS = {'ES': 0, 'G': 1, 'Delay2': 2, 'Delay3': 3}
ARMS = tuple(rule+s for rule in DELAYS for s in ('', '_one'))
CONTROLS = ('Delay3', 'Delay3_one')
METRICS = ('full', 'partial', 'unblock', 'R', 'order', 'focal', 'focal_direct', 'focal_order')
FIELDS = ('before', 'previous_history', 'arms', 'after', 'history')


def protocol(formal, actor, bank):
    base = formal/'depth'/str(actor)
    old = formal/'confirm'/str(actor)
    check_fit(old, actor, bank)
    ref = read(old/'protocol.json')
    run = read(base/'protocol.json')
    done = read(base/'complete.json')
    assert run['schema'] == 'five-depth-v1' and run['mode'] == 'depth'
    assert run['actor'] == done['actor'] == actor
    assert all(run[k] == ref[k] for k in ('width', 'window', 'horizon', 'engines', 'model'))
    assert done['worlds'] == SIZES and read(base/'bank.json') == bank
    assert (done['acquisition_lanes'], done['evaluation_lanes']) == (640, 1600)
    return base, old


def check_queries(row):
    from compare_panels import prepared
    steps, queries = {}, {}
    for arm, data in row['arms'].items():
        prepared(row, arm)
        delay = DELAYS[arm.removesuffix('_one')]
        cap = 1 if arm.endswith('_one') else 3
        used, masks = set(), set()
        for j, (decision, audit) in enumerate(zip(data['decisions'], data['query_audit'], strict=True)):
            step, mask, target, key = decision
            u, v = audit['ordinary_u'], audit['challenge_u']
            assert steps.setdefault(step, u) == u and queries.setdefault(j, v) == v
            if len(used) == cap == 1:
                assert audit['reason'] == 'cap_one'
            if key is None:
                dist = accumulate(audit['support'])
                assert target == next((t for t, c in zip('ABCDE', dist) if c > u), None)
                continue
            assert row['phase'] == 'acq' and j >= delay and len(used) < cap
            assert key not in used and mask not in masks
            c = data['challenges'][len(used)]
            assert (c['selection_index'], c['pair_key'], c['probe_target']) == (j, key, target)
            used.add(key)
            masks.add(mask)
        assert len(used) == len(data['challenges'])
    same_prefix(row['arms'])


def compare_controls(row, old, differences):
    for arm in CONTROLS:
        a, b = row['arms'][arm], old['arms'][arm]
        fields = [k for k in FIELDS if k != 'arms' and row[k][arm] != old[k][arm]]
        fields += sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k])
        if not fields:
            continue
        _, actor, stream, world = row['identity']
        change = dict(actor=actor, stream=stream, phase=row['phase'], ordinal=row['ordinal'],
                      world=world, arm=arm, fields=fields)
        if 'actions' in fields:
            n = min(len(a['actions']), len(b['actions']))
            change['first_different_action'] = 1 + next(
                (i for i in range(n) if a['actions'][i] != b['actions'][i]), n)
        if 'R' in fields:
            change.update(confirm_R=b['R'], depth_R=a['R'])
        differences.append(change)


def de_events(data):
    """Keep the requested target first: DE disputes the reversal, ED challenges its repair."""
    out = acquisition(data, 'DE')
    for t in 'ABCDE':
        out['hit_'+t] = int(data['first_hit_steps'][t] is not None)
    directed = Counter(''.join(c['pair']) for c in data['challenges'])
    for i, j in product('ABCDE', repeat=2):
        if i != j:
            out['probe_'+i+j] = directed[i+j]
    assert out['probe_DE'] == out['focal']
    assert sum(n for key, n in out.items() if key.startswith('probe_')) == out['challenges']
    return out


def read_stream(base, old, actor, stream, bank, differences):
    from reduce_five import graph_stats
    counts = {arm: Counter() for arm in ARMS}
    depth = Counter()
    previous = None
    for phase in SIZES:
        for i, entry in enumerate(bank[f'P2_{stream}'][phase], 1):
            world = entry['world']
            file = Path(f'DE_{stream}')/f'{phase}_{world}.json'
            row, ref = read(base/file), read(old/file)
            for data, mode, arms in ((row, 'depth', ARMS), (ref, 'confirm', CONTROLS)):
                assert data['mode'] == mode and data['schema'] == f'five-{mode}-v1'
                assert data['identity'] == ['DE', actor, stream, world]
                assert (data['phase'], data['ordinal'], data['start_digest']) == (phase, i, entry['digest'])
                assert all(set(data[k]) == set(arms) for k in FIELDS)
            compare_controls(row, ref, differences)
            if previous is None:
                assert not any(row['previous_history'].values())
                first = row['before']['ES']
                assert all(g == first for g in row['before'].values())
                assert (first['alpha'][19], first['beta'][19]) == (1, 9)
                assert (first['alpha'][23], first['beta'][23]) == (9, 1)
            else:
                assert row['before'] == previous['after']
                assert row['previous_history'] == previous['history']
            check_queries(row)
            if phase == 'acq':
                for arm, data in row['arms'].items():
                    counts[arm].update(de_events(data))
                previous = row
            else:
                assert row['history'] == row['previous_history']
                for arm, data in row['arms'].items():
                    depth[arm] += data['canonical_prefix_depth']
    for arm, c in counts.items():
        g = graph_stats(previous['after'][arm], 'DE')
        assert g['full31'] == g['graph_exact'] == g['direction_full'] == int(c['order'] >= 9)
        assert g['direction_partial'] == int(c['order'] == 8)
        assert g['wrong_edge_off'] == int(c['order'] >= 8)
        c.update(full=g['full31'], partial=g['direction_partial'], unblock=g['wrong_edge_off'],
                 R=depth[arm]/(5*SIZES['eval']))
    return counts


def summarize(cells, fits):
    """Counts span all eight runs. Intervals and contrasts use four paired fit means."""
    def value(actor, arm, metric):
        values = [cells[actor, s][arm][metric] for s in STREAMS]
        if metric == 'R':
            return sum(round(v*5*SIZES['eval']) for v in values)
        return sum(values)

    def estimate(arm, metric, reference=None):
        denom = len(STREAMS) * (5*SIZES['eval'] if metric == 'R' else 1)
        values = [(value(a, arm, metric) - (value(a, reference, metric) if reference else 0))/denom
                  for a in fits]
        if reference:
            return dict(paired(values), positive=sum(v > 0 for v in values),
                        negative=sum(v < 0 for v in values), tied=values.count(0))
        from reduce_five import exact_interval
        return dict(by_fit=values, mean=fmean(values), interval=exact_interval(values))

    totals, per_run, contrasts = {}, {}, {}
    for arm in ARMS:
        rows = [cells[a, s][arm] for a in fits for s in STREAMS]
        totals[arm] = {m: (fmean if m == 'R' else sum)(r[m] for r in rows) for m in rows[0]}
        per_run[arm] = {m: estimate(arm, m) for m in METRICS}
    pairs = [(rule+s, 'G'+s) for s in ('', '_one') for rule in ('Delay3', 'ES', 'Delay2')]
    pairs.extend((rule+'_one', rule) for rule in DELAYS)
    for arm, ref in pairs:
        contrasts[f'{arm}-{ref}'] = {m: estimate(arm, m, ref) for m in METRICS}
    return dict(arms=totals, per_run=per_run, contrasts=contrasts)


def read_fit(formal, actor, bank, differences):
    base, old = protocol(formal, actor, bank)
    return {(actor, s): read_stream(base, old, actor, s, bank, differences) for s in STREAMS}


def controls(fits, differences):
    n = len(fits)*len(STREAMS)*sum(SIZES.values())
    return dict(comparisons_per_arm=n, arms=list(CONTROLS), identical=not differences,
                differing_episodes=len(differences), differences=differences)


def reduce_group(formal, group, bank, gaps, out):
    fits = GROUPS[group]
    cells, differences = {}, []
    for actor in fits:
        cells.update(read_fit(formal, actor, bank, differences))
        print('verified', actor, flush=True)
    rows = [dict(actor=a, prior='DE', stream=s, arm=arm, **cells[a, s][arm])
            for a, s, arm in product(fits, STREAMS, ARMS)]
    summary = dict(mode='depth', group=group, actors=fits, streams=STREAMS, excluded_worlds=gaps,
                   primary='Delay3-G', controls=controls(fits, differences),
                   interval='95% descriptive percentile; 256 whole-fit resamples, linear interpolation',
                   results={'DE': summarize(cells, fits)})
    out.mkdir(parents=True, exist_ok=True)
    prefix = out/f'depth_{group}'
    prefix.with_suffix('.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf8')
    with prefix.with_suffix('.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(group, len(rows), 'rows; control differences:', len(differences),
          'Delay3 minus G, full repair:', summary['results']['DE']['contrasts']['Delay3-G']['full'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Contains formal/depth and formal/confirm.')
    parser.add_argument('--five', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--group', choices=GROUPS)
    selection.add_argument('--check-fit', type=int, choices=sum(GROUPS.values(), ()),
                           help='Validate one complete training path and print checks without writing files.')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O.')
    if not args.check_fit and args.out is None:
        parser.error('Specify --out to write the tables.')
    sys.path.insert(0, str(args.five.resolve(strict=True)))
    formal = args.root/'formal'
    bank, excluded = (read(formal/'depth'/name) for name in ('bank.json', 'exclusions.json'))
    assert bank == read(formal/'confirm'/'bank.json')
    assert excluded == read(formal/'confirm'/'exclusions.json')
    gaps = check_bank(bank)
    for stream, phase in product(STREAMS, SIZES):
        assert gaps[f'{stream}_{phase}'] == [r['world'] for r in excluded[f'P2_{stream}'][phase]]
    if args.check_fit:
        differences = []
        read_fit(formal, args.check_fit, bank, differences)
        print(json.dumps(dict(actor=args.check_fit, controls=controls([args.check_fit], differences))))
        return
    for group in ([args.group] if args.group else GROUPS):
        reduce_group(formal, group, bank, gaps, args.out)


if __name__ == '__main__':
    main()
