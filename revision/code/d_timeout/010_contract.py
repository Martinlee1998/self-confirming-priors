"""Dependency-free frozen PC3-v9 scientific contract validation."""
from __future__ import annotations

from typing import Any, Mapping

SCHEMA = "alpagd-pc3-v9-observation-consistent/v1"
TARGETS = ("place_table", "make_wood_pickaxe", "collect_stone", "make_stone_pickaxe", "collect_iron")
PILOT_TARGETS = (TARGETS[2], TARGETS[4])
CONTROLLERS = (2026081901, 2026081902, 2026081903, 2026081904)
NAMESPACES = {
    "benchmark": (1160001, 1160999), "teacher_train_C": (1161001, 1161999),
    "teacher_train_E": (1162001, 1162999), "teacher_gate_C": (1163001, 1163999),
    "teacher_gate_E": (1164001, 1164999), "pilot_dagger": (1165001, 1165999),
    "pilot_ppo": (1166001, 1167999), "pilot_eval": (1168001, 1168999),
    "expansion_demo": (1169001, 1170999), "expansion_dagger": (1171001, 1172999),
    "expansion_ppo": (1173001, 1175999), "gate3": (1176001, 1177999),
    "diagnostics": (1178001, 1179999), "formal": (1180001, 1189999),
}
LOCK_KEYS = ("environment", "teacher_gate", "throughput", "training", "dagger", "ppo", "remote", "wsl", "formal")
VALID_NEGATIVE_ENDPOINTS = (
    "VALID_OBSERVATION_CONSISTENT_TEACHER_NOT_ESTABLISHED",
    "VALID_PILOT_NO_E_IMPROVEMENT",
    "VALID_LEARNED_EXECUTOR_NOT_QUALIFIED",
    "VALID_FORMAL_POSITIVE_CONTROL_NOT_ESTABLISHED",
)
TOP_LEVEL_KEYS = {"schema", "status", "claim", "world_namespaces", "observable_boundary", "teacher",
                  "learner", "selection", "teacher_mini_gate", "throughput", "pilot", "expansion",
                  "gate3", "formal", "execution_lock"}


def _equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f"PC3-v9 {label} drift")


def validate_config(config: Mapping[str, Any]) -> bool:
    _equal(set(config), TOP_LEVEL_KEYS, "top-level fields")
    _equal(config.get("schema"), SCHEMA, "schema")
    _equal(config.get("status"), "STATIC_REVIEW_ONLY", "status")
    _equal(config.get("claim"), "pixels plus public agent state/ego-motion", "claim")
    _equal({k: tuple(v) for k, v in config.get("world_namespaces", {}).items()}, NAMESPACES, "namespaces")
    intervals = sorted((start, end) for start, end in NAMESPACES.values())
    if any(start > end or (i and intervals[i - 1][1] >= start) for i, (start, end) in enumerate(intervals)):
        raise ValueError("PC3-v9 namespaces overlap")
    boundary = config.get("observable_boundary", {})
    _equal(boundary.get("local_crop"), [9, 7], "local crop")
    _equal(boundary.get("rendered_viewport"), [64, 64, 3], "pixels")
    _equal((boundary.get("inventory_items"), boundary.get("achievements")), (16, 22), "public vectors")
    forbidden = {"env", "view", "seed", "absolute_position", "full_map", "world_cells", "rng", "future", "planner_state"}
    if set(boundary.get("forbidden", ())) != forbidden:
        raise ValueError("PC3-v9 forbidden capability boundary drift")
    _equal(boundary.get("allows_ego_delta_from_adjacent_absolute_positions_at_adapter_only"), True,
           "ego-delta adapter allowance")
    _equal(set(boundary), {"local_crop", "rendered_viewport", "inventory_items", "achievements",
                           "allows_ego_delta_from_adjacent_absolute_positions_at_adapter_only", "forbidden"},
           "observable boundary fields")
    teacher = config.get("teacher", {})
    _equal(teacher, {"priority": ["local_survival_recovery", "seen_target_or_required_resource",
                                  "nearest_reachable_frontier"],
                     "bfs_seen_cells_only": True,
                     "frontier_tie_break": "relative_belief_then_fixed_action_order",
                     "imitation_weight": 1.0}, "teacher")
    learner = config.get("learner", {})
    _equal(learner, {"claim": "pixels plus public agent state/ego-motion",
                     "core_inputs": ["pixels", "normalized_public_hud16", "achieved22", "prev_action",
                                     "prev_observable_achievement_delta", "ego_delta", "facing"],
                     "target_after_gru_only": True, "target_age_after_gru_only": True,
                     "option_heads": 5,
                     "hidden_reset": "terminated_or_truncated_or_auto_reset_only",
                     "target_switch_resets_hidden": False, "hud_normalization_divisor": 9}, "learner")
    _equal(config.get("selection"), {"rule": "ascending_first_qualifying_before_outcomes",
                                     "replacement": False,
                                     "option_base": "prerequisites_complete_target_unfinished_nonterminal_initial_target_absent_all_fixed_streams",
                                     "exact4_static_iron_as_applicable": True}, "selection")
    gate = config.get("teacher_mini_gate", {})
    _equal(gate, {"worlds_per_target": 8, "streams": [0, 1, 2, 3], "attempts_per_target": 32,
                  "horizon": 2000, "c_success_min": 24, "initially_unseen_e_success_min": 16,
                  "run_all": True, "replacement": False,
                  "failure_endpoint": VALID_NEGATIVE_ENDPOINTS[0]}, "teacher mini-gate")
    throughput = config.get("throughput", {})
    _equal(throughput, {"workers": [8, 16], "actual_steps_each": 262144, "tie_percent": 5,
                        "tie_select_workers": 8, "weights_discarded": True,
                        "scientific_worlds_touched": False}, "throughput")
    pilot = config.get("pilot", {})
    expected_pilot = {"controller_seed": CONTROLLERS[0], "targets": list(PILOT_TARGETS), "bc_updates": 30000,
                      "chunk_length": 256, "burn_in": 64,
                      "chunk_hidden": "no_grad_reconstruct_from_episode_start", "dagger_rounds": 2,
                      "dagger_rollouts_per_round": 32, "dagger_updates_per_round": 10000,
                      "ppo_steps": 2097152, "ppo_kl_beta": 0.01,
                      "ppo_option_starts": "C_E_uniform", "ppo_reference": "frozen_post_dagger",
                      "ppo_rng": "fixed_common_counter_rng",
                      "ppo_optimizer": {"recurrent": True, "rollout_steps": 256, "gamma": 0.99,
                                        "gae_lambda": 0.95, "clip": 0.2, "value_coef": 0.5,
                                        "entropy_coef": 0.01, "optimizer": "Adam",
                                        "learning_rate": 0.00025, "grad_norm": 1.0, "epochs": 4},
                      "ppo_reward": {"current_target_first_hit": 1.0, "death": -1.0, "step": -0.001},
                      "pilot_eval_trials_per_target": 16, "bc_eval_once": True, "final_ppo_eval_once": True,
                      "promotion": "ppo_E_at_least_1_and_strictly_greater_than_BC_E",
                      "failure_endpoint": VALID_NEGATIVE_ENDPOINTS[1]}
    _equal(pilot, expected_pilot, "pilot")
    expansion = config.get("expansion", {})
    _equal(expansion, {"requires_pilot_pass": True, "controller_seeds": list(CONTROLLERS),
                       "option_attempts_per_target": 16,
                       "option_horizons": {"place_table": 500, "make_wood_pickaxe": 500,
                                           "collect_stone": 2000, "make_stone_pickaxe": 500,
                                           "collect_iron": 2000},
                       "full_chain_attempts": 32, "full_chain_horizon": 10000,
                       "bc_updates": 30000, "dagger_rounds": 2,
                       "dagger_full_chain_rollouts_per_round": 16,
                       "ppo_steps_per_controller": 10485760,
                       "ppo_optimizer": "same_as_pilot"}, "expansion")
    gate3 = config.get("gate3", {})
    _equal(gate3, {"worlds": 12, "streams": 2, "trials": 24, "horizon": 10000,
                   "scheduler": "direct_list_A_to_E", "controller_e_min": 16,
                   "controllers_required": 3, "controllers_total": 4,
                   "failure_endpoint": VALID_NEGATIVE_ENDPOINTS[2]}, "Gate3")
    formal = config.get("formal", {})
    _equal((formal.get("worlds"), formal.get("streams"), formal.get("secondary_horizon"), formal.get("primary_horizon")),
           (40, 2, 5000, 10000), "formal design")
    _equal(formal.get("arms"), ["Correct", "P1", "P2", "P3", "P4", "G0"], "formal arms")
    _equal(formal.get("early_stop"), False, "formal early-stop")
    _equal(formal.get("failure_endpoint"), VALID_NEGATIVE_ENDPOINTS[3], "formal negative endpoint")
    _equal(formal.get("requires_gate3_pass"), True, "formal prerequisite")
    _equal(formal.get("selected_controllers"), "lowest3_qualified_seeds", "formal controller selection")
    _equal(formal.get("thresholds"), {"correct_min": 0.60,
                                      "correct_minus_mean_permutation_min": 0.25,
                                      "correct_minus_g0_min": 0.20,
                                      "world_cluster_paired_95ci_lower_gt": 0.0,
                                      "holm_one_sided_p_lt": 0.05,
                                      "seeds_positive_min": 2, "seeds_total": 3,
                                      "none_effect_lt": -0.10, "permutations_won_min": 3,
                                      "permutations_total": 4, "permutation_margin_min": 0.10},
           "formal thresholds")
    _equal(formal.get("wsl_evaluation_only"), {"after_remote_positive": True,
                                                "exactly_once": True, "retrain": False,
                                                "any_valid_completion_is_terminal": True,
                                                "writes_training": False},
           "WSL evaluation-only")
    _equal(set(formal), {"requires_gate3_pass", "selected_controllers", "worlds", "streams", "arms",
                         "secondary_horizon", "primary_horizon", "early_stop", "failure_endpoint",
                         "thresholds", "wsl_evaluation_only"}, "formal fields")
    _equal(config.get("execution_lock"), {key: True for key in LOCK_KEYS}, "execution locks")
    return True


def pilot_promoted(*, bc_e: int, ppo_e: int) -> bool:
    return 0 <= int(bc_e) <= 16 and 1 <= int(ppo_e) <= 16 and int(ppo_e) > int(bc_e)


def gate3_qualified(*, e_successes: int) -> bool:
    return 16 <= int(e_successes) <= 24
