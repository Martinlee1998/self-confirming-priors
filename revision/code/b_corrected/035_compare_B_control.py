"""Reconcile the complete B numerical correction with the original grid."""
import argparse
import gzip
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def index(rows, contrast=False):
    result = {}
    for row in rows:
        key = tuple(row['key'])
        if contrast:
            key += tuple(row['control'])
        assert key not in result
        result[key] = row
    return result


def script_rows(root):
    result = {}
    instrumentation = {'seconds': [], 'stable_reorders': []}
    for path in sorted((root / 'graph' / 'script').rglob('rows.jsonl.gz')):
        assert (path.parent / 'complete.json').is_file(), path
        with gzip.open(path, 'rt', encoding='utf-8') as handle:
            for line in handle:
                row = json.loads(line)
                assert row['actor'] == 'script'
                key = tuple(row[name] for name in
                            ('actor', 'prior', 'phase', 'stream', 'arm', 'cut', 'seed'))
                assert key not in result, key
                for name in instrumentation:
                    if name in row:
                        instrumentation[name].append(row.pop(name))
                result[key] = row
    assert len(result) == 3584, len(result)
    return result, {key: dict(count=len(values), total=sum(values))
                    for key, values in instrumentation.items()}


def compare_scripts(original, corrected):
    left, li = script_rows(original)
    right, ri = script_rows(corrected)
    assert left.keys() == right.keys()
    changes = []
    for key in sorted(left):
        if left[key] != right[key]:
            changes.append(dict(key=key, fields=[k for k in left[key].keys() | right[key].keys()
                                                if left[key].get(k) != right[key].get(k)]))
    return dict(passed=not changes, physical_rows=3584,
                native_actions=sum(row['native_steps'] for row in right.values()),
                original_instrumentation=li, corrected_instrumentation=ri,
                excluded_instrumentation_only=['seconds', 'stable_reorders'],
                substantive_mismatches=changes,
                compared_fields='All raw row fields except wall time and the pre-sort object-enumeration counter.')


def reconcile(old, new, coupling, script):
    assert old['verified'] and new['verified'] and coupling['passed'] and script['passed']
    assert old['actors'] == new['actors'] and len(new['actors']) == 15
    assert old['physical'] == new['physical'] == coupling['physical_episodes'] == 39424
    assert old['totals']['acquisition'] == new['totals']['acquisition'] == 11264
    assert old['totals']['evaluation'] == new['totals']['evaluation'] == 28160
    assert coupling['primitive_first_divergences'] == coupling['physics_violations'] == 0
    assert coupling['neural_episodes'] == 35840 and coupling['script_rows_inventoried_only'] == script['physical_rows'] == 3584
    assert new['totals']['actions'] == coupling['neural_native_actions'] + script['native_actions']
    groups = {}
    for phase in ('acquisition', 'evaluation'):
        left, right = index(old[phase]), index(new[phase])
        assert left.keys() == right.keys()
        changes = []
        for key in sorted(left):
            before, after = left[key], right[key]
            assert before['episodes'] == after['episodes'] == (key[-1] if phase == 'acquisition' else 64)
            delta = {field: after.get(field, 0) - before.get(field, 0)
                     for field in before.keys() | after.keys() if field != 'key'
                     and before.get(field, 0) != after.get(field, 0)}
            if delta:
                changes.append(dict(key=key, counter_differences=delta))
        groups[phase] = dict(registered_cells=len(left), cells_with_any_changed_counter=len(changes), changes=changes)
    left, right = index(old['contrasts'], True), index(new['contrasts'], True)
    assert left.keys() == right.keys()
    contrasts = []
    for key in sorted(left):
        before, after = left[key], right[key]
        assert before['n'] == after['n'] == 64
        contrasts.append(dict(key=key, original=before, corrected=after,
                              effect_difference={field: after['delta'][field] - before['delta'][field]
                                                 for field in after['delta']}))
    return dict(verified=True, independent_replication=False, pooled=False,
                physical=39424, original_counts=old['totals'], corrected_counts=new['totals'],
                actors=new['actors'], all_registered_contrasts=contrasts,
                group_comparison=groups, script_substantive_equal=True)


def emit(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-formal', type=Path, required=True)
    parser.add_argument('--corrected-formal', type=Path, required=True)
    parser.add_argument('--original-audit', type=Path, required=True)
    parser.add_argument('--corrected-audit', type=Path, required=True)
    parser.add_argument('--coupling', type=Path, required=True)
    parser.add_argument('--script-out', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert not args.script_out.exists() and not args.out.exists()
    script = compare_scripts(args.original_formal, args.corrected_formal)
    emit(args.script_out, script)
    assert script['passed'], 'Original/control script rows differ beyond the two known instrumentation fields.'
    result = reconcile(read(args.original_audit), read(args.corrected_audit), read(args.coupling), script)
    emit(args.out, result)
    print(json.dumps({k: result[k] for k in ('verified', 'physical', 'original_counts', 'corrected_counts', 'script_substantive_equal')}))


if __name__ == '__main__':
    main()
