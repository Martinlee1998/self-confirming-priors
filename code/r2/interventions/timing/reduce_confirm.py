"""Validate the new-map challenge-cap experiment and summarize each four-fit group."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from itertools import accumulate, product
import json
from pathlib import Path
from statistics import fmean
import sys

from reduce_timing import acquisition, paired, read, same_prefix
from run_timing import BC, PPO
from train_confirm import CONFIRM

GROUPS = {'PPO': PPO, 'BC': BC, 'newBC': CONFIRM}
STREAMS = (851, 852)
RULES = {'P2': ('G',), 'CD': ('G', 'Delay2'), 'DE': ('Delay3',)}
SIZES = {'acq': 40, 'eval': 100}
SCHEMA = 'five-confirm-v1'


def check_bank(bank):
    """Retain the admitted IDs, including any gaps in the qualification range."""
    gaps = {}
    for stream, phase in product(STREAMS, SIZES):
        ids = [item['world'] for item in bank[f'P2_{stream}'][phase]]
        start = 33650001 + 1000*(stream-851) + (200 if phase == 'eval' else 0)
        assert len(ids) == SIZES[phase] and ids == sorted(set(ids))
        assert start <= ids[0] and ids[-1] < start + SIZES[phase] + 16
        gaps[f'{stream}_{phase}'] = sorted(set(range(start, ids[-1]+1)) - set(ids))
    return gaps


def check_fit(folder, actor, bank):
    record = read(folder/'protocol.json')
    done = read(folder/'complete.json')
    assert record['schema'] == SCHEMA and record['mode'] == 'confirm'
    assert record['actor'] == done['actor'] == record['model']['actor'] == actor
    assert record['model']['role'] and len(record['model']['sha256']) == 64
    assert (record['width'], record['window'], record['horizon']) == (32, 1000, 10000)
    assert done['worlds'] == SIZES and not (record.get('smoke') or done.get('smoke'))
    assert (done['acquisition_lanes'], done['evaluation_lanes']) == (640, 1600)
    assert read(folder/'bank.json') == bank, f'Different map bank for actor {actor}'


def check_queries(row):
    from compare_panels import prepared
    from selectors_r2 import DELAY
    step_draws, tie_draws = {}, {}
    for name, arm in row['arms'].items():
        prepared(row, name)  # timing, hits, directed counts and frozen evaluation
        delay = DELAY[name.removesuffix('_one')]
        cap = 1 if name.endswith('_one') else 3
        challenges = arm['challenges']
        seen, masks, pairs = 0, set(), set()
        for j, (q, audit) in enumerate(zip(arm['decisions'], arm['query_audit'], strict=True)):
            step, mask, target, key = q
            u, v = audit['ordinary_u'], audit['challenge_u']
            assert step_draws.setdefault(step, u) == u and tie_draws.setdefault(j, v) == v
            if seen == cap == 1:
                assert audit['reason'] == 'cap_one'
            if key is None:
                ordinary = next((t for t, c in zip('ABCDE', accumulate(audit['support'])) if c > u), None)
                assert target == ordinary
                continue
            assert row['phase'] == 'acq' and j >= delay and seen < cap
            assert key not in pairs and mask not in masks
            c = challenges[seen]
            assert (c['selection_index'], c['pair_key'], c['probe_target']) == (j, key, target)
            masks.add(mask)
            pairs.add(key)
            seen += 1
        assert seen == len(challenges)
    same_prefix(row['arms'])


def read_stream(folder, actor, prior, stream, bank):
    from reduce_five import FOCAL, graph_stats
    names = [r+s for r in RULES[prior] for s in ('', '_one')]
    counts = {n: Counter() for n in names}
    depths = {n: [] for n in names}
    previous = None
    for phase in SIZES:
        for i, entry in enumerate(bank[f'P2_{stream}'][phase], 1):
            world = entry['world']
            row = read(folder/f'{prior}_{stream}'/f'{phase}_{world}.json')
            assert row['mode'] == 'confirm' and row['schema'] == SCHEMA
            assert row['identity'] == [prior, actor, stream, world]
            assert (row['phase'], row['ordinal'], row['start_digest']) == (phase, i, entry['digest'])
            for key in ('arms', 'before', 'after', 'previous_history', 'history'):
                assert set(row[key]) == set(names)
            if previous is None:
                assert not any(row['previous_history'].values())
                first = row['before'][names[0]]
                assert all(g == first for g in row['before'].values())
                stats = graph_stats(first, prior)
                assert stats['forward'] == .1 and stats['reverse'] == .9
            else:
                assert row['before'] == previous['after']
                assert row['previous_history'] == previous['history']
            check_queries(row)
            if phase == 'acq':
                for name in names:
                    counts[name].update(acquisition(row['arms'][name], FOCAL[prior]))
                previous = row
            else:
                assert row['history'] == row['previous_history']
                for name in names:
                    depths[name].append(row['arms'][name]['canonical_prefix_depth'])
    for name, c in counts.items():
        g = graph_stats(previous['after'][name], prior)
        assert g['full31'] == g['graph_exact'] == g['direction_full'] == int(c['order'] >= 9)
        assert g['direction_partial'] == int(c['order'] == 8)
        assert g['wrong_edge_off'] == g['full31'] + g['direction_partial']
        c.update(full=g['full31'], partial=g['direction_partial'], unblock=g['wrong_edge_off'],
                 R=fmean(depths[name])/5)
    return counts


def summarize(cells, fits):
    """Aggregate counts over eight runs; contrast caps per stream, then per fit."""
    results = {}
    for prior, rules in RULES.items():
        totals, contrasts = {}, {}
        for rule in rules:
            one = rule + '_one'
            for arm in (rule, one):
                rows = [cells[prior, a, s][arm] for a in fits for s in STREAMS]
                totals[arm] = {m: (fmean if m == 'R' else sum)(r[m] for r in rows) for m in rows[0]}
            metrics = {}
            for m in ('full', 'R', 'order', 'partial', 'unblock', 'focal', 'focal_direct', 'focal_order'):
                by_fit = []
                for actor in fits:
                    pairs = [cells[prior, actor, s] for s in STREAMS]
                    # Work in whole achievements before dividing, so opposing streams cancel exactly.
                    if m == 'R':
                        unit = 5*SIZES['eval']
                        delta = sum(round(c[one][m]*unit) - round(c[rule][m]*unit) for c in pairs)
                        by_fit.append(delta/(len(pairs)*unit))
                    else:
                        by_fit.append(fmean(c[one][m] - c[rule][m] for c in pairs))
                metrics[m] = dict(paired(by_fit), positive=sum(x > 0 for x in by_fit),
                                  negative=sum(x < 0 for x in by_fit), tied=by_fit.count(0))
            contrasts[f'{one}-{rule}'] = metrics
        results[prior] = dict(arms=totals, contrasts=contrasts)
    return results


def reduce_group(root, group, bank, gaps, out):
    fits = GROUPS[group]
    cells, table = {}, []
    for actor in fits:
        folder = root/str(actor)
        check_fit(folder, actor, bank)
        for prior, stream in product(RULES, STREAMS):
            counts = read_stream(folder, actor, prior, stream, bank)
            cells[prior, actor, stream] = counts
            for name, c in counts.items():
                table.append(dict(actor=actor, prior=prior, stream=stream, arm=name, **c))
        print('verified', actor, flush=True)
    summary = dict(mode='confirm', group=group, actors=fits, streams=STREAMS, excluded_worlds=gaps,
                   results=summarize(cells, fits))
    out.mkdir(parents=True, exist_ok=True)
    prefix = out/f'confirm_{group}'
    prefix.with_suffix('.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf8')
    with prefix.with_suffix('.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(group, len(table), 'rows; CD Delay2 cap one minus three, full repair:',
          summary['results']['CD']['contrasts']['Delay2_one-Delay2']['full'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'five', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--group', choices=GROUPS, help='Default: all three groups, reported separately.')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O.')
    sys.path.insert(0, str(args.five.resolve(strict=True)))
    root = args.root/'formal'/'confirm'
    bank = read(root/'bank.json')
    gaps = check_bank(bank)
    excluded = read(root/'exclusions.json')
    for stream, phase in product(STREAMS, SIZES):
        assert gaps[f'{stream}_{phase}'] == [e['world'] for e in excluded[f'P2_{stream}'][phase]]
    for group in ([args.group] if args.group else GROUPS):
        reduce_group(root, group, bank, gaps, args.out)


if __name__ == '__main__':
    main()
