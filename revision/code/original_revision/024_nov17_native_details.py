"""Reconstruct initial target probabilities and paired native-order feasibility."""
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / 'revision_neucom_20261117/experiments/real_priors'
FOCAL = ('make_iron_sword', 'eat_cow')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def initial_distribution(nodes, prior):
    def probability(a, b):
        value = prior.get((a, b), .01)
        alpha, beta = 10 * value, 10 * (1 - value)
        return alpha / (alpha + beta)
    eligible = [b for b in nodes if not any(a != b and probability(a, b) > .5 for a in nodes)]
    if not eligible:
        obstruction = {b: sum(probability(a, b) for a in nodes if a != b) for b in nodes}
        minimum = min(obstruction.values())
        eligible = [b for b in nodes if math.isclose(obstruction[b], minimum, abs_tol=1e-12)]
    return {node: 1 / len(eligible) if node in eligible else 0. for node in nodes}


def main():
    nodes = read(ROOT / 'experiments/alpagd_rl/reference/alpagd_reference_graph_crafter_v1.json')['nodes']
    proposals = []
    for index in (1, 2, 3):
        proposal = read(ROOT / f'results/alpagd_g7_prompt_schema_repair_capture_v1/parsed_outputs/repair_prior_{index}.json')
        proposals.append({(edge['from_achievement'], edge['to_achievement']): edge['prior_probability']
                          for edge in proposal['edge_priors']})
    mean = {(a, b): sum(prior.get((a, b), .01) for prior in proposals) / 3
            for a in nodes for b in nodes if a != b}
    local = rows(RAW / 'natural_reset_rows.jsonl')
    assert len(local) == 256
    probabilities = []
    for label, prior in zip(('proposal1', 'proposal2', 'proposal3', 'mean3'), [*proposals, mean]):
        cohort = [row for row in local if row['proposal'] == label]
        assert sorted(row['seed'] for row in cohort) == list(range(1660001, 1660065))
        ablated = dict(prior)
        ablated[FOCAL] = .01
        arms = {}
        for arm, graph in (('numeric', prior), ('iron_soft_not_blocking', ablated)):
            distribution = initial_distribution(nodes, graph)
            cow_probability = distribution['eat_cow']
            assert all(row['arms'][arm]['initial_mask_all_zero'] for row in cohort)
            assert all(abs(row['arms'][arm]['initial_cow_probability'] - cow_probability) < 1e-12
                       for row in cohort)
            arms[arm] = {'initial_cow_probability': cow_probability,
                         'eligible_targets': [node for node in nodes if distribution[node] > 0],
                         'cow_hit_worlds': sum(row['arms'][arm]['cow_achievement_count'] > 0 for row in cohort),
                         'worlds': len(cohort)}
        probabilities.append({'proposal': label, 'arms': arms})
    feasibility = rows(RAW / 'planner_feasibility_rows.jsonl')
    assert len(feasibility) == 8
    details, per_seed = [], {}
    for row in feasibility:
        assert row['steps'] == len(row['trace']) <= 1024
        first = {}
        for event in row['trace']:
            for target in event['new_hits']:
                first.setdefault(target, event['step'])
        recorded = {event['achievement']: event['step'] for event in row['first_hits']}
        assert first == recorded
        requested = tuple(row['forced_order'])
        assert set(requested) == set(FOCAL)
        both = all(target in first for target in requested)
        actual = tuple(sorted(requested, key=first.get)) if both and first[requested[0]] != first[requested[1]] else None
        achieved = actual == requested
        per_seed.setdefault(row['seed'], {})[requested] = achieved
        details.append({'seed': row['seed'], 'requested_order': requested,
                        'focal_first_hits': {target: first.get(target) for target in requested},
                        'requested_strict_order_achieved': achieved, 'steps': row['steps']})
    assert len(per_seed) == 4 and all(set(group) == {FOCAL, FOCAL[::-1]} for group in per_seed.values())
    result = {'natural_reset_initial_probabilities': probabilities,
              'feasibility': {'episodes': len(feasibility), 'worlds': len(per_seed),
                              'same_seed_both_strict_orders': sorted(seed for seed, group in per_seed.items() if all(group.values())),
                              'rows': details}}
    destination = Path(__file__).with_suffix('.json')
    destination.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
