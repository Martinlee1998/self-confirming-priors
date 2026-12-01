"""Acquisition-only mechanism counts, reconciled to complete independent A audit."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from audit_native_increment import measure, read, records


def main():
    p = argparse.ArgumentParser()
    p.add_argument('formal', type=Path)
    p.add_argument('independent', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    independent = read(a.independent)
    assert independent['verified'] is True
    assert independent['counts']['acquisition'] == 13824
    complete = read(a.formal / 'complete.json')
    assert all(complete[k] == independent['counts'][k] for k in ('acquisition', 'evaluation', 'actions'))
    cells, arms = defaultdict(Counter), defaultdict(Counter)
    observed = set()
    for fit in (41101001, 41101002):
        for path in sorted((a.formal / str(fit)).glob('acq_*.jsonl.gz')):
            for row in records(path):
                assert row['phase'] == 'acquisition' and row['snapshot_depth'] is None and row['fit'] == fit
                key = fit, row['proposal'], row['stream'], row['initialization'], row['arm']
                identity = (*key, row['ordinal'])
                assert identity not in observed
                observed.add(identity)
                measure(row, cells[key])
                arm = arms[row['initialization'], row['arm']]
                measure(row, arm)
                arm.update(probe_windows=sum(d['probe'] is not None for d in row['decisions']))
    expected = {tuple(r['key']): {k: v for k, v in r.items() if k != 'key'} for r in independent['acquisition']}
    assert {k: dict(v) for k, v in cells.items()} == expected
    assert len(observed) == 13824
    total = Counter()
    for value in arms.values():
        total.update(value)
    result = dict(verified=True, descriptive_only=True, acquisition_only=True,
                  independent_complete_grid_counts=independent['counts'],
                  independent_acquisition_cells_exactly_reconciled=len(cells),
                  acquisition_totals=dict(total),
                  arms=[dict(mode=key[0], arm=key[1], **value) for key, value in sorted(arms.items())],
                  probe_definition='decisions whose archived probe field is not null',
                  credited_challenge_definition='sum of discriminating flags in archived ES_pair_credits',
                  witness_increment_definition='sum of beta_added in archived witnesses',
                  soft_reactivation_definition='length of archived newly_numeric_active_soft',
                  policy_executions=0, environment_resets=0, provider_calls=0)
    with a.out.open('x', encoding='utf8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
