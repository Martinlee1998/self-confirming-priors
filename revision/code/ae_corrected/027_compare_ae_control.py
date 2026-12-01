"""Compare complete original/control A or E reductions without pooling rows."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def indexed(rows):
    result = {tuple(row['key']): row for row in rows}
    assert len(result) == len(rows)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('original', type=Path)
    parser.add_argument('corrected', type=Path)
    parser.add_argument('coupling', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    old, new, coupling = map(read, (args.original, args.corrected, args.coupling))
    assert old['verified'] and new['verified'] and coupling['passed']
    assert old['denominators'] == new['denominators']
    assert old['matched_world_keys'] == new['matched_world_keys']
    for phase in ('acquisition', 'evaluation'):
        assert old['counts'][phase] == new['counts'][phase]
    assert coupling['episodes'] == new['counts']['acquisition'] + new['counts']['evaluation']
    assert coupling['native_actions'] == new['counts']['actions']
    assert coupling['primitive_first_divergences'] == coupling['physics_violations'] == 0
    groups = {}
    for phase in ('acquisition', 'evaluation'):
        left, right = indexed(old[phase]), indexed(new[phase])
        assert left.keys() == right.keys()
        changes = []
        for key in sorted(left):
            before, after = left[key], right[key]
            assert before['n'] == after['n']
            delta = {field: after.get(field, 0) - before.get(field, 0)
                     for field in before.keys() | after.keys() if field != 'key'
                     and before.get(field, 0) != after.get(field, 0)}
            if delta:
                changes.append(dict(key=key, counter_differences=delta))
        groups[phase] = dict(registered_cells=len(left), cells_with_any_changed_counter=len(changes),
                             changes=changes)
    left, right = indexed(old['summaries']), indexed(new['summaries'])
    assert left.keys() == right.keys()
    summaries = [dict(key=key, original=left[key], corrected=right[key],
                      corrected_minus_original_coverage=right[key]['delta_coverage']-left[key]['delta_coverage'],
                      corrected_minus_original_cow_rate=right[key]['delta_cow_rate']-left[key]['delta_cow_rate'])
                 for key in sorted(left)]
    result = dict(verified=True, independent_replication=False, pooled=False,
                  source_original=args.original.name, source_corrected=args.corrected.name,
                  source_coupling=args.coupling.name, original_counts=old['counts'],
                  corrected_counts=new['counts'], denominators=new['denominators'],
                  original_primary=old['primary'], corrected_primary=new['primary'],
                  group_comparison=groups, all_registered_contrasts=summaries)
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({name: result[name] for name in
                      ('verified', 'original_counts', 'corrected_counts', 'original_primary', 'corrected_primary')}))


if __name__ == '__main__':
    main()
