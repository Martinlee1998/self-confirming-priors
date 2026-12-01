"""Read-only source audit plus explicitly controlled object-level mechanism tests.

No API, training, checkpoint loading, natural rollout or neural evaluation.
Outputs are confined to this directory. Run with repository Python.
"""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace, ModuleType

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]

def read(rel):
    return json.loads((ROOT / rel).read_text(encoding='utf-8'))

def fingerprint(rel):
    p = ROOT / rel
    return {'path': rel, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}

def main():
    source = 'results/alpagd_g7_prompt_schema_repair_capture_v1/'
    reference = read('experiments/alpagd_rl/reference/alpagd_reference_graph_crafter_v1.json')
    ref = {(e['from_achievement'], e['to_achievement']) for e in reference['edges'] if e['edge_type'] != 'none'}
    supported = {'place_table', 'make_wood_pickaxe', 'collect_stone', 'make_stone_pickaxe', 'collect_iron'}
    rows = []
    inputs = [source + 'capture_manifest.json', source + 'redacted_repair_capture_completions.json']
    for i in range(1, 4):
        rel = source + f'parsed_outputs/repair_prior_{i}.json'
        inputs.append(rel)
        proposal = read(rel)
        edges = [e for e in proposal['edge_priors'] if e['edge_type'] != 'none']
        positive = {(e['from_achievement'], e['to_achievement']) for e in edges}
        discrepancies = []
        for e in edges:
            pair = (e['from_achievement'], e['to_achievement'])
            if pair not in ref:
                category = ('soft_facilitator_not_a_necessity_claim' if e['edge_type'] == 'soft_facilitator'
                            else 'possible_transitive_dependency_not_direct_reference_edge')
                discrepancies.append({'edge': e, 'classification': category,
                                      'both_endpoints_in_existing_v10_target_set': set(pair) <= supported})
        rows.append({'proposal': rel, 'node_count': len(proposal['node_priors']),
                     'all_non_none_edge_count': len(edges), 'reference_discrepancies': discrepancies,
                     'missing_reference_pairs': sorted(ref - positive),
                     'threshold_05_discrepancies': [d for d in discrepancies if d['edge']['prior_probability'] >= .5],
                     'proven_behaviorally_harmful_error_count': 0})
    report = {'scope': 'All three saved independent schema-repair proposals; no cherry-picking.',
              'provenance': read(source + 'capture_manifest.json'), 'input_fingerprints': [fingerprint(p) for p in inputs],
              'proposals': rows,
              'controller': {'verified_code_target_set': sorted(supported), 'all22_controller_verified': False,
                             'note': 'Primitive action count is not goal competency. No eat_cow or iron_sword trained goal established.'},
              'limitations': ['Static reference disagreement does not prove a false causal edge.',
                              'Soft sword-to-cow edges are plausibly useful combat facilitators, not hard prerequisites.',
                              'Extra pickaxe-to-tool hard edges may be transitively necessary from a natural empty start.',
                              'No observed missing reference pair in these three proposals; do not claim genuine omission recovery.',
                              'Any multi-error deletion/insertion or branch perturbation would be synthetic unless independently sourced.']}
    (OUT / 'proposal_audit.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    tests = {'evidence_level': 'Controlled calls to original Player._do_object / _make, not natural Env.step trajectories or neural policy.', 'rows': [], 'failures': []}
    try:
        # Process-local compatibility only; no dependency or environment file edited.
        import ruamel.yaml as yaml
        yaml.safe_load = lambda text: yaml.YAML(typ='safe', pure=True).load(text)
        sys.path.insert(0, str(ROOT / 'external/SEA_dependencies/crafter_footoredo'))
        import numpy as np
        # Load original object implementation without optional recorder/wandb imports.
        package = ModuleType('crafter')
        package.__path__ = [str(ROOT / 'external/SEA_dependencies/crafter_footoredo/crafter')]
        sys.modules['crafter'] = package
        from crafter import objects
        tests['source'] = fingerprint('external/SEA_dependencies/crafter_footoredo/crafter/objects.py')
        for vanilla in (True, False):
            for sword in (None, 'wood_sword', 'stone_sword', 'iron_sword'):
                world = SimpleNamespace(random=np.random.RandomState(17), vanila=vanilla)
                player = objects.Player(world, (0, 0))
                cow = objects.Cow(world, (0, 1))
                if sword:
                    player.inventory[sword] = 1
                trace = []
                for step in range(1, 5):
                    before = cow.health
                    player._do_object(cow)
                    trace.append({'call': step, 'cow_health_before': before, 'cow_health_after': cow.health,
                                  'eat_cow': player.achievements['eat_cow']})
                    if player.achievements['eat_cow']:
                        break
                tests['rows'].append({'mode': 'vanilla' if vanilla else 'fork_default_nonvanilla', 'sword': sword,
                                      'all_achievement_counters_initially_zero': True,
                                      'inventory_intervention': sword, 'trace': trace})
        # Local inventory intervention is deliberately NOT a natural-start refutation.
        for tool in ('stone_pickaxe', 'stone_sword', 'iron_pickaxe', 'iron_sword'):
            world = SimpleNamespace(random=np.random.RandomState(17), vanila=True,
                                    nearby=lambda pos, distance: (['table', 'furnace'], None))
            player = objects.Player(world, (0, 0))
            for item, count in objects.constants.make[tool]['uses'].items():
                player.inventory[item] = count
            player._make(tool)
            tests['rows'].append({'test': 'controlled_crafting_without_pickaxe_achievement', 'tool': tool,
                                  'achievements': {k: v for k, v in player.achievements.items() if v},
                                  'interpretation': 'Local recipe non-requirement only; materials supplied by intervention.'})
    except Exception as exc:
        tests['failures'].append({'type': type(exc).__name__, 'message': str(exc)})
    (OUT / 'mechanism_tests.json').write_text(json.dumps(tests, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'proposals': len(rows), 'controlled_tests': len(tests['rows']), 'failures': tests['failures']}))

if __name__ == '__main__':
    main()
