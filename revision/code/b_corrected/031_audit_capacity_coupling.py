"""Exact policy-prefix and native-physics coupling in the complete B control.

All neural priors, arms, budgets and actor stages are included. Script rows are
counted but have a separate deterministic original-to-control equality check.
"""
from collections import defaultdict
import argparse
import gzip
import json
from pathlib import Path

FIELDS = ("reset_state_sha256", "reset_rgb_sha256", "primitive_uniform_sha256", "decision_uniform_sha256")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("formal", type=Path)
    parser.add_argument("--expected-episodes", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists(), "Use a new receipt path."
    groups = defaultdict(list)
    fingerprints = {}
    episodes = actions = physical = script_rows = 0
    for path in sorted((args.formal / 'graph').rglob("rows.jsonl.gz")):
        assert (path.parent / 'complete.json').is_file(), path
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                row = json.loads(line)
                physical += 1
                if row['actor'] == 'script':
                    script_rows += 1
                    continue
                key = (row["actor"], row["phase"], row["stream"], row["seed"])
                prints = tuple(row[name] for name in FIELDS)
                assert fingerprints.setdefault(key, prints) == prints
                a = bytes(row["actions"])
                assert len(a) == row["native_steps"]
                commands = [(d["start_step"], d["target"]) for d in row["decisions"]]
                assert commands and commands[0][0] == 0
                assert all(x[0] < y[0] for x, y in zip(commands, commands[1:]))
                hits = tuple(sorted(row["first_hit_steps"].items()))
                identity = [path.relative_to(args.formal).as_posix(), line_number,
                            row["prior"], row["arm"], row["cut"]]
                endpoint = (row["health"], row["native_return"], row["stop_reason"])
                groups[key].append((a, commands, hits, identity, endpoint))
                episodes += 1
                actions += len(a)
    assert physical == args.expected_episodes == 39424
    assert script_rows == 3584 and episodes == 35840
    violations = []
    physics_violations = []
    physics_violation_count = physics_prefix_checks = identical_action_endpoint_checks = 0
    violation_count = compared_shared_prefix_decisions = unique_prefix_decisions = 0
    for group, rows in sorted(groups.items()):
        # A trie gives exact prefix equality without probabilistic hashes and
        # avoids comparing all pairs of repeated arm trajectories.
        root = {}
        physics_root = [(), False, {}, None]
        endpoints = {}
        for a, commands, hits, identity, endpoint in rows:
            signature = (hits, endpoint[0], endpoint[1], endpoint[2].startswith("native_"))
            if a in endpoints:
                identical_action_endpoint_checks += 1
                if endpoints[a][0] != signature:
                    physics_violation_count += 1
                    if len(physics_violations) < 20:
                        physics_violations.append({"kind": "identical_actions_unequal_endpoint",
                                                   "first_record": endpoints[a][1], "different_record": identity})
            else:
                endpoints[a] = (signature, identity)
            physics_node = physics_root
            for step, action in enumerate(a, 1):
                if physics_node[1]:
                    physics_violation_count += 1
                    if len(physics_violations) < 20:
                        physics_violations.append({"kind": "continuation_after_native_termination",
                                                   "first_record": physics_node[3], "different_record": identity,
                                                   "step": step})
                mask_after = tuple(name for name, hit_step in hits if hit_step <= step)
                native_terminal = step == len(a) and endpoint[2].startswith("native_")
                choices = physics_node[2]
                if action in choices:
                    physics_prefix_checks += 1
                    next_node = choices[action]
                    if next_node[0] != mask_after or next_node[1] != native_terminal:
                        physics_violation_count += 1
                        if len(physics_violations) < 20:
                            physics_violations.append({"kind": "identical_action_prefix_unequal_hits_or_native_end",
                                                       "first_record": next_node[3], "different_record": identity,
                                                       "step": step})
                else:
                    choices[action] = [mask_after, native_terminal, {}, identity]
                physics_node = choices[action]
            node = root
            command = 0
            for step, action in enumerate(a):
                if command + 1 < len(commands) and commands[command + 1][0] == step:
                    command += 1
                start, target = commands[command]
                mask = tuple(name for name, hit_step in hits if hit_step <= step)
                key = (target, step - start, mask)
                if key not in node:
                    node[key] = ({}, identity)
                    unique_prefix_decisions += 1
                else:
                    compared_shared_prefix_decisions += 1
                choices, first_identity = node[key]
                if choices and action not in choices:
                    violation_count += 1
                    if len(violations) < 100:
                        violations.append({"actor_phase_stream_seed": group, "step_zero_based": step,
                                           "target": target, "age_steps": step - start,
                                           "prior_actions": list(choices), "different_action": action,
                                           "first_record": first_identity, "different_record": identity})
                node = choices.setdefault(action, {})
    result = {"passed": violation_count == 0 and physics_violation_count == 0,
              "physical_episodes": physical, "neural_episodes": episodes,
              "script_rows_inventoried_only": script_rows, "neural_native_actions": actions,
              "actor_phase_stream_map_groups": len(groups),
              "shared_prefix_decisions_compared": compared_shared_prefix_decisions,
              "unique_prefix_decisions": unique_prefix_decisions,
              "primitive_first_divergences": violation_count,
              "examples_up_to_100": violations,
              "physics_prefix_checks": physics_prefix_checks,
              "identical_action_endpoint_checks": identical_action_endpoint_checks,
              "physics_violations": physics_violation_count,
              "physics_examples_up_to_20": physics_violations,
              "definition": "Within the same neural actor/phase/stream/map and reset/primitive-draw fingerprints, all prior actions and requested targets/ages agree; current requested target/age and achieved mask also agree. All priors, arms, snapshots and fourteen actors are included. Script rows are counted here and require separate deterministic original-to-control equality; they do not use a neural policy."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("examples_up_to_100", "physics_examples_up_to_20", "definition")}))
    assert result["passed"], "Identical recorded policy histories still yield different primitive actions."


if __name__ == "__main__":
    main()
