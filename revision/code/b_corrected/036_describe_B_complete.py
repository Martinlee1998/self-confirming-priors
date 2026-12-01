"""Check the reporting grid against the independent raw reconstruction."""
import argparse
import json
from pathlib import Path


def summarize(audit, grid):
    assert audit['verified'] and audit['physical'] == 39424
    assert not grid['original_only']
    ev = {tuple(r['key']): r for r in audit['evaluation']}
    ac = {tuple(r['key']): r for r in audit['acquisition']}
    ct = {(tuple(r['key']), tuple(r['control'])): r for r in audit['contrasts']}
    checked = 0
    output = []
    for group in grid['focal_graphs']:
        prior, arm, k = group['prior'], group['rule'], group['acquisition_worlds']
        src, target = group['source'], group['target']
        pair = src + '>' + target
        for fit in group['fits_with_four_repeated_streams']:
            actor = fit['actor']
            active = 0
            before, after, coverage = [], [], []
            for stream in range(4):
                key = actor, prior, stream, arm, k
                base = ev[actor, prior, stream, 'initial', 0]
                current = ev[key]
                c = ct[key, ('initial', 0)]
                evidence = ac[key]
                assert abs(c['focal'][pair]['probability'] - fit['p_at_cut'][stream]) < 1e-12
                active += c['focal'][pair]['active']
                assert evidence.get(pair + ':forward', 0) == fit['forward_worlds'][stream]
                assert evidence.get(pair + ':reverse', 0) == fit['reverse_worlds'][stream]
                assert evidence.get(pair + ':dependent_only', 0) == fit['unpaired_target_worlds'][stream]
                b, a = base.get('hit:' + target, 0), current.get('hit:' + target, 0)
                assert b == fit['focal_hits_of_64_at_K0'][stream]
                assert a == fit['focal_hits_of_64_at_cut'][stream]
                d = (current['coverage'] - base['coverage']) / 64
                assert abs(d - c['delta']['coverage']) < 1e-12
                assert abs(d - fit['coverage_change_per_world'][stream]) < 1e-12
                before.append(b)
                after.append(a)
                coverage.append(d)
                checked += 1
            assert active == fit['active_of_four']
            output.append(dict(condition=group['condition'], actor=actor, prior=prior,
                               rule=arm, budget=k, target=target, active_of_four=active,
                               hits_K0_per_stream=before, hits_K_per_stream=after,
                               coverage_delta_per_stream=coverage))
    assert checked == 352
    return dict(verified=True, matched_reporting_cells=checked,
                physical=audit['physical'], actions=audit['totals']['actions'],
                repeated_map_bank_size=64, streams_per_fit=4,
                fits=output)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--grid', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    r = summarize(json.loads(a.audit.read_text()), json.loads(a.grid.read_text()))
    with a.out.open('x', encoding='utf8') as f:
        json.dump(r, f, indent=2)
        f.write('\n')
    print(json.dumps({k: v for k, v in r.items() if k != 'fits'}))
