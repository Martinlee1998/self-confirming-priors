"""Check final-revision records and recompute tabulations from saved data."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding='utf8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label):
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12),
            f'{label}: {actual} != {expected}')


def quantile(values, probability):
    values = sorted(values)
    index = (len(values) - 1) * probability
    lower = math.floor(index)
    upper = math.ceil(index)
    return values[lower] + (values[upper] - values[lower]) * (index - lower)


def interval_check(samples, recorded, label):
    for actual, expected in zip((quantile(samples, .025), quantile(samples, .975)), recorded):
        close(actual, expected, label)


def record_integrity():
    records = read('records.json')['files']
    for row in records:
        path = (HERE / row['file']).resolve()
        require(path.is_relative_to(HERE), f'Invalid record path: {path}')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        require(digest == row['sha256'], f'Record checksum mismatch: {row["file"]}')
    registry = read('llm/call_registry.json')
    calls = registry['calls']
    require(len(calls) == registry['api_call_count'] == 49, 'Expected 49 recorded API calls')
    require(len({c['call_key'] for c in calls}) == 49, 'Duplicate call keys')
    for call in calls:
        for field in ('prompt_record', 'response_record'):
            path = (HERE / call[field]).resolve()
            require(path.is_relative_to(HERE) and path.is_file(), f'Missing {field}')
    local = registry['local_instrument']
    require((HERE / local['response_record']).is_file(), 'Missing local scoring records')
    return dict(files=len(records), api_calls_recorded=len(calls), linked_api_records=98,
                cohorts=dict(Counter(c['cohort'] for c in calls)),
                eligible_by_cohort=dict(Counter(c['cohort'] for c in calls if c['eligible'])),
                local_scored_prompts=local['capture_calls'])


def branching():
    panel = read('inputs/complex_independent.json')['panel']
    structures = ['intact', 'single', 'double', 'missing', 'combined']
    rules = ['N_paired', 'ES_paired', 'N_witness']
    expected_cow = [13, 13, 13, 14, 15, 12, 14, 12, 12, 11, 13, 11, 13, 14, 13]
    rows = []
    for structure, rule in itertools.product(structures, rules):
        acquire = [v for k, v in panel.items() if k.split('|')[3:] == [structure, rule, 'acquisition']]
        frozen = [v for k, v in panel.items() if k.split('|')[3:] == [structure, rule, 'frozen']]
        require(len(acquire) == len(frozen) == 4, 'Expected four graphs per CS20 row')
        blockers = []
        if structure in ('single', 'double', 'combined'):
            blockers.append('make_iron_sword->eat_cow')
        if structure in ('double', 'combined'):
            blockers.append('collect_diamond->eat_cow')
        removed = sum(all(r['last_graph'][edge] <= .5 for edge in blockers) for r in acquire) if blockers else None
        learned = sum(r['last_graph']['collect_wood->place_table'] > .5 for r in acquire) if structure in ('missing', 'combined') else None
        cow = sum(r['measures']['eat_cow'] for r in frozen)
        worlds = sum(r['measures']['worlds'] for r in frozen)
        require(cow == expected_cow[len(rows)] and worlds == 96, 'S1 frozen count mismatch')
        if blockers:
            require(removed == (3 if rule == 'N_witness' else 0), 'S1 blocker count mismatch')
        if learned is not None:
            require(learned == 4, 'S1 omission count mismatch')
        rows.append(dict(structure=structure, rule=rule, graphs=4,
                         inserted_blockers_removed=removed, omitted_edge_learned=learned,
                         frozen_cow_hits=cow, frozen_executions=worlds))
    return rows


def request_order():
    data = read('inputs/c_complete_results.json')
    groups = defaultdict(list)
    for row in data['groups']:
        cohort = 'controls' if row['actor'].startswith(('archived_', 'enriched512_')) else 'primary'
        groups[row['source'], row['target'], row['horizon'], cohort].append(row)
    pairs = [('collect_wood', 'place_table'), ('place_table', 'make_wood_pickaxe'),
             ('make_wood_pickaxe', 'collect_stone'), ('collect_stone', 'place_stone')]
    expected = {
        'primary': [[2, 2, 3], [2, 3, 2], [4, 1, 2], [4, 1, 2], [1, 1, 5], [1, 1, 5], [4, 1, 2], [4, 1, 2]],
        'controls': [[2, 1, 1], [1, 2, 1], [4, 0, 0], [4, 0, 0], [2, 1, 1], [3, 0, 1], [3, 0, 1], [3, 0, 1]],
    }
    output = []
    for index, ((source, target), horizon) in enumerate(itertools.product(pairs, (192, 1024))):
        item = dict(source=source, target=target, horizon=horizon)
        for cohort, count in [('primary', 7), ('controls', 4)]:
            rows = groups[source, target, horizon, cohort]
            require(len(rows) == count and all(r['paired_maps'] == 128 for r in rows), 'C20 actor/map count mismatch')
            deltas = [r['now_hit'] - r['defer_hit'] for r in rows]
            counts = [sum(x > 0 for x in deltas), sum(x == 0 for x in deltas), sum(x < 0 for x in deltas)]
            require(counts == expected[cohort][index], 'S2 actor comparison mismatch')
            item[cohort + '_more_equal_fewer'] = counts
        output.append(item)
    endpoint = [r for r in data['groups'] if r['horizon'] == 1024]
    successes = sum(r['now_hit'] + r['defer_hit'] for r in endpoint)
    violations = sum(r['now_physical_counterexamples'] + r['defer_physical_counterexamples'] for r in endpoint)
    require(successes == 8765 and violations == 0, 'C20 physical-order endpoint mismatch')
    return dict(rows=output, physical_order_1024=dict(successes=successes, counterexamples=violations))


def mechanism():
    paths = sorted((HERE / 'inputs/v15_raw').glob('controller_*/stream_*/world_*.json'))
    require(len(paths) == 160, 'Expected complete 160-row mechanism census')
    counts = Counter()
    after = []
    for path in paths:
        data = json.loads(path.read_text(encoding='utf8'))
        es, ordinary = data['arms']['ES'], data['arms']['N']
        if not any(c['pair'] == ['A', 'B'] for c in es['es_challenges']):
            continue
        first = es['first_hit_steps']['A']
        require(first is not None and es['first_hit_steps']['B'] is None, 'Unexpected first-hit order')
        require([(c['pair'], c['mask']) for c in es['es_challenges']] == [(['A', 'B'], '00000'), (['C', 'B'], '10000')], 'Unexpected challenge sequence')
        rest = es['step_count'] - first
        require(es['target_action_counts'] == dict(A=first, B=0, C=rest, D=0, E=0), 'Unexpected requested target')
        require(rest < 1000 and es['stop_reason'] == 'TERMINAL', 'Unexpected stopping condition')
        counts['forward_worlds'] += 1
        counts['paired_N_B_hit'] += ordinary['first_hit_steps']['B'] is not None
        after.append(rest)
    require(counts == dict(forward_worlds=66, paired_N_B_hit=52), 'Mechanism census mismatch')
    return dict(source_rows=160, **counts, next_target_C=66, ever_target_B=0,
                terminal_before_C_timeout=66,
                post_table_actions=dict(min=min(after), max=max(after), median=statistics.median(after)))


def exact_intervals():
    checked = []

    def visit(node, label):
        if isinstance(node, dict):
            if 'unit_values' in node and 'ci95' in node:
                units = node['unit_values']
                values = [units[key] for key in sorted(units)]
                close(statistics.mean(values), node['mean'], label)
                if 'stratified by PPO/imitation' in node['method']:
                    strata = [[value for key, value in units.items() if str(key).startswith(prefix)] for prefix in ('2026', '2900')]
                    require([len(s) for s in strata] == [4, 2], 'Unexpected DTC training-family composition')
                    draws = [[statistics.mean(v) for v in itertools.product(s, repeat=len(s))] for s in strata]
                    samples = [(4 * a + 2 * b) / 6 for a, b in itertools.product(*draws)]
                else:
                    samples = [statistics.mean(v) for v in itertools.product(values, repeat=len(values))]
                require(len(samples) == node['ordered_resamples'], 'Unexpected enumeration count')
                interval_check(samples, node['ci95'], label)
                checked.append(label)
            for key, value in node.items():
                visit(value, label + '/' + key)
        elif isinstance(node, list):
            for index, value in enumerate(node):
                visit(value, label + '/' + str(index))

    for path in sorted((HERE / 'uncertainty').glob('*.json')):
        visit(read('uncertainty/' + path.name), path.name)
    counts = read('uncertainty/b9b_fit_uncertainty_and_requests.json')['placement_counts']
    placements = {}
    for arm in ('initial', 'N_paired'):
        rows = [r for r in counts if r['phase'] == 'evaluation' and r['fit'].startswith('enriched_') and r['arm'] == arm]
        require(len(rows) == 4, 'Expected four full-corpus fits')
        placements[arm] = {key: sum(r[key] for r in rows) for key in ('episodes', 'hits', 'requests')}
    require(placements['initial'] == dict(episodes=1024, hits=276, requests=446), 'Fixed placement count mismatch')
    require(placements['N_paired'] == dict(episodes=1024, hits=1, requests=2), 'Ordinary placement count mismatch')
    return dict(exact_intervals_checked=len(checked), labels=checked, B20_placement_counts=placements)


def sampled_intervals():
    try:
        import numpy as np
    except ImportError as error:
        raise SystemExit('The --bootstrap option requires NumPy; see requirements-bootstrap.txt.') from error
    checked = []
    for cohort, contrasts in read('uncertainty/b9a_proposal_uncertainty.json').items():
        for name, row in contrasts.items():
            means = row['proposal_means']
            strata = [[v for k, v in means.items() if k.startswith('pro_')],
                      [v for k, v in means.items() if not k.startswith('pro_')]]
            rng = np.random.default_rng(20261121)
            samples = sum(np.array(s)[rng.integers(len(s), size=(100000, len(s)))].sum(axis=1) for s in strata) / len(means)
            close(float(np.mean(list(means.values()))), row['mean'], name)
            interval_check(samples, row['ci95'], name)
            checked.append(cohort + '/proposal/' + name)
    for cohort, data in read('uncertainty/b9a_paired_map_uncertainty.json').items():
        for name, row in data['contrasts'].items():
            maps = {ast.literal_eval(k): v for k, v in row['map_means'].items()}
            strata = [np.array([v for k, v in sorted(maps.items()) if k[0] == stream]) for stream in sorted({k[0] for k in maps})]
            rng = np.random.default_rng(20261121)
            samples = sum(np.concatenate([v[rng.integers(len(v), size=(1000, len(v)))].mean(axis=1) for _ in range(100)]) for v in strata) / len(strata)
            close(float(np.mean(list(maps.values()))), row['mean'], name)
            interval_check(samples, row['ci95'], name)
            checked.append(cohort + '/paired_map/' + name)
    return dict(numpy=np.__version__, seed=20261121, resamples_per_interval=100000,
                intervals_checked=len(checked), labels=checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap', action='store_true', help='Also recompute 100,000-draw proposal/map intervals; requires NumPy.')
    args = parser.parse_args()
    result = dict(integrity=record_integrity(), S1=branching(), S2=request_order(),
                  mechanism=mechanism(), uncertainty=exact_intervals(),
                  policy_executions=0, provider_calls=0,
                  scope='S1/S2 from saved aggregate inputs; mechanism from all 160 included world records; uncertainty from saved resampling units, not new raw-trajectory reduction.')
    if args.bootstrap:
        result['bootstrap'] = sampled_intervals()
    else:
        result['bootstrap'] = 'not run; use --bootstrap with NumPy'
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
