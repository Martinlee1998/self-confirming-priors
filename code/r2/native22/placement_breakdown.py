"""Break down coverage and stone placement from the tables written by reduce22.py."""
import argparse
import csv
import json
from itertools import product
from math import isclose
from pathlib import Path


def coverage(root, cohort, label):
    summary = json.loads((root / f'{cohort}_summary.json').read_text(encoding='utf-8'))
    data = summary['contrasts']['G_paired_64 - fixed']['coverage']
    proposals = data['by_proposal']
    if set(proposals) != set(summary['proposals']):
        raise ValueError(f'Incomplete proposals: {label}')
    for values in (data['by_fit'], list(proposals.values())):
        if not isclose(sum(values) / len(values), data['delta'], abs_tol=1e-12):
            raise ValueError(f'Inconsistent coverage mean: {label}')
    print(f'{label}: G - fixed = {data["delta"]:+.6f}')
    for fit, delta in zip(summary['fits'], data['by_fit'], strict=True):
        print(f'  fit {fit}: {delta:+.6f}')
    print('  Mean across fits for each proposal:',
          ' '.join(f'{p}: {v:+.6f}' for p, v in proposals.items()))
    for unit in ('map', 'proposal'):
        lo, hi = data[unit + '_ci95']
        print(f'  Paired {unit} interval (95%): [{lo:+.6f}, {hi:+.6f}]')


def placement(rows, rule):
    base = rule + '_paired'
    arms = (base, base + '_restore_stone', base + '_restore_incoming')
    cells = {}
    for r in rows:
        if r['cut'] != '64' or r['arm'] not in arms:
            continue
        key = (int(r['fit']), int(r['stream']), r['arm'])
        if key in cells or r['slot'] != 'pro_2' or int(r['maps']) != 64:
            raise ValueError(f'Duplicate or unexpected cell: {key}')
        cells[key] = r
    fits, streams = range(42110001, 42110005), range(4)
    if cells.keys() != set(product(fits, streams, arms)):
        raise ValueError(f'Expected four fits x four streams x three arms: {rule}')
    groups = {0: [], 1: []}
    for fit, stream in product(fits, streams):
        # Group every edit by the stone gate in its unedited parent graph.
        active = int(cells[fit, stream, base]['focal_active'])
        counts = tuple(int(cells[fit, stream, arm]['placement']) for arm in arms)
        if not active and len(set(counts)) != 1:
            raise ValueError(f'Placement changed in a no-edit cell: {fit}, {stream}, {rule}')
        groups[active].append(counts)
    for active, group in groups.items():
        if group:
            totals = [sum(col) for col in zip(*group)]
            print(rule, active, len(group), 64 * len(group), *totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis_directory', type=Path)
    root = parser.parse_args().analysis_directory
    coverage(root, 'A', 'Initial')
    coverage(root, 'E', 'Validation')
    with (root / 'B_cells.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    print('Rule Stone_gate_active Graphs Episodes No_edit Reset_stone Reset_all_four')
    for rule in ('N', 'ES'):
        placement(rows, rule)


if __name__ == '__main__':
    main()
