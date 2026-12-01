"""Unintervened Crafter 1.8.3 reset/step diagnostic with a frozen local script."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import ruamel.yaml as yaml
yaml.safe_load = lambda text: yaml.YAML(typ='safe', pure=True).load(text)
import crafter
from crafter import constants, objects
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
from downstream_sensitivity import ROOT, original_methods, graph

def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')

def action_script(info, target, rng, facing):
    pos = np.asarray(info['player_pos'])
    sem = info['semantic']
    inv = info['inventory']
    materials = {name: i + 1 for (i, name) in enumerate(constants.materials)}
    cow_id = len(materials) + 2
    desired = {'eat_cow': cow_id, 'collect_wood': materials['tree'], 'collect_drink': materials['water'], 'collect_sapling': materials['grass'], 'collect_stone': materials['stone'], 'collect_coal': materials['coal'], 'collect_iron': materials['iron']}.get(target)
    if target.startswith('make_'):
        return (target, facing)
    if target == 'wake_up':
        return ('sleep', facing)
    if target.startswith('place_'):
        return (target, facing)
    if desired is not None:
        points = []
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                p = pos + np.array([dx, dy])
                if np.all(p >= 0) and np.all(p < sem.shape) and (sem[tuple(p)] == desired):
                    points.append((abs(dx) + abs(dy), dx, dy))
        if points:
            (_, dx, dy) = min(points)
            if abs(dx) + abs(dy) == 1 and facing == (dx, dy):
                return ('do', facing)
            if abs(dx) >= abs(dy) and dx:
                direction = ('move_right', (1, 0)) if dx > 0 else ('move_left', (-1, 0))
            elif dy:
                direction = ('move_down', (0, 1)) if dy > 0 else ('move_up', (0, -1))
            else:
                direction = ('do', facing)
            return direction
    direction = [('move_left', (-1, 0)), ('move_right', (1, 0)), ('move_up', (0, -1)), ('move_down', (0, 1))][int(rng.integers(4))]
    return direction

def run(ns, q, seed):
    env = crafter.Env(seed=seed)
    obs = env.reset()
    initial_hash = hashlib.sha256(obs.tobytes()).hexdigest()
    info = {'inventory': env._player.inventory.copy(), 'achievements': env._player.achievements.copy(), 'semantic': env._sem_view(), 'player_pos': env._player.pos.copy()}
    assert not any(info['achievements'].values())
    mask = {n: False for n in ns['TARGETS']}
    provider = ns['TargetProvider'](graph(ns, q), mutable=False)
    target_rng = np.random.default_rng(seed + 19000000)
    action_rng = np.random.default_rng(seed + 29000000)
    u = float(target_rng.random())
    initial_distribution = provider.distribution(mask, 0)
    target = provider.select(mask, 0, u)
    selections = [{'step': 0, 'target': target, 'uniform': u}]
    facing = (0, 1)
    trace = []
    hits = []
    for step in range(1, 129):
        (action, facing) = action_script(info, target, action_rng, facing)
        (obs, reward, done, after) = env.step(env.action_names.index(action))
        new = [n for n in ns['TARGETS'] if after['achievements'][n] > info['achievements'][n]]
        hits.extend(({'step': step, 'achievement': n, 'count': after['achievements'][n]} for n in new))
        trace.append({'step': step, 'target': target, 'action': action, 'position': [int(v) for v in after['player_pos']], 'cow_count': after['achievements']['eat_cow'], 'new_hits': new, 'done': bool(done)})
        mask = {n: bool(after['achievements'][n]) for n in ns['TARGETS']}
        info = after
        if done:
            break
        if target in new:
            u = float(target_rng.random())
            target = provider.select(mask, 0, u)
            selections.append({'step': step, 'target': target, 'uniform': u})
            if target is None:
                break
    return {'seed': seed, 'initial_rgb_sha256': initial_hash, 'initial_mask_all_zero': True, 'initial_cow_probability': initial_distribution[ns['TARGETS'].index('eat_cow')], 'selections': selections, 'steps': len(trace), 'cow_achievement_count': int(info['achievements']['eat_cow']), 'cow_selections': sum((s['target'] == 'eat_cow' for s in selections)), 'first_hits': hits, 'trace': trace}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--count', type=int, default=64)
    args = ap.parse_args()
    assert 1 <= args.count <= 64
    label = 'natural_reset' if args.count == 64 else 'natural_smoke'
    nodes = json.loads((ROOT / 'experiments/alpagd_rl/reference/alpagd_reference_graph_crafter_v1.json').read_text())['nodes']
    (ns, _) = original_methods(nodes)
    qs = []
    for i in (1, 2, 3):
        raw = json.loads((ROOT / f'results/alpagd_g7_prompt_schema_repair_capture_v1/parsed_outputs/repair_prior_{i}.json').read_text())
        qs.append({(e['from_achievement'], e['to_achievement']): e['prior_probability'] for e in raw['edge_priors']})
    pairs = [(a, b) for a in nodes for b in nodes if a != b]
    qs.append({pair: sum((q.get(pair, 0.01) for q in qs)) / 3 for pair in pairs})
    manifest = {'version': importlib.metadata.version('crafter'), 'module_path': crafter.__file__, 'environment_source_sha256': hashlib.sha256((Path(crafter.__file__).parent / 'env.py').read_bytes()).hexdigest(), 'seed_start': 1660001, 'seed_count': args.count, 'max_steps': 128, 'target_window': 'until hit or 128 total episode steps', 'graph_frozen': True, 'native_reset_and_step': True, 'state_interventions': False, 'script_observation': 'radius-four native semantic labels + inventory/player_pos; privileged local ground truth, not RGB or PPO input', 'unsupported_goals': 'No resource acquisition for recipes or placements; direct action only. Local greedy chase/harvest and random walk, not all22 competence.', 'yaml_compatibility': 'process-only safe_load alias; installed package source not changed', 'pid': os.getpid()}
    test_env = crafter.Env(seed=1660001)
    assert test_env._sem_view._obj_ids[objects.Cow] == len(constants.materials) + 2
    save(OUT / f'{label}_manifest.json', manifest)
    results = []
    start = time.time()
    for (labelq, q) in zip(('proposal1', 'proposal2', 'proposal3', 'mean3'), qs):
        ablated = dict(q)
        ablated['make_iron_sword', 'eat_cow'] = 0.01
        for seed in range(1660001, 1660001 + args.count):
            pair = {arm: run(ns, v, seed) for (arm, v) in [('numeric', q), ('iron_soft_not_blocking', ablated)]}
            assert pair['numeric']['initial_rgb_sha256'] == pair['iron_soft_not_blocking']['initial_rgb_sha256']
            row = {'proposal': labelq, 'seed': seed, 'arms': pair}
            results.append(row)
            with (OUT / f'{label}_rows.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(row) + '\n')
        print(labelq, len(results), 'elapsed', round(time.time() - start, 1), flush=True)
    summary = []
    for name in ('proposal1', 'proposal2', 'proposal3', 'mean3'):
        group = [r for r in results if r['proposal'] == name]
        summary.append({'proposal': name, 'matched_pairs': len(group), 'arms': {a: {'cow_initial_probability': group[0]['arms'][a]['initial_cow_probability'], 'cow_initial_selected': sum((r['arms'][a]['selections'][0]['target'] == 'eat_cow' for r in group)), 'cow_selections': sum((r['arms'][a]['cow_selections'] for r in group)), 'cow_hit_worlds': sum((r['arms'][a]['cow_achievement_count'] > 0 for r in group)), 'steps': sum((r['arms'][a]['steps'] for r in group))} for a in ('numeric', 'iron_soft_not_blocking')}, 'cow_hit_gained': sum((r['arms']['iron_soft_not_blocking']['cow_achievement_count'] > 0 and r['arms']['numeric']['cow_achievement_count'] == 0 for r in group)), 'cow_hit_lost': sum((r['arms']['numeric']['cow_achievement_count'] > 0 and r['arms']['iron_soft_not_blocking']['cow_achievement_count'] == 0 for r in group))})
    save(OUT / f'{label}_summary.json', {'manifest': manifest, 'elapsed_seconds': time.time() - start, 'results': summary})
if __name__ == '__main__':
    main()
