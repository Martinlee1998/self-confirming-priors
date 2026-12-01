"""Frozen, dependency-free PC-3 contract validation."""

from __future__ import annotations

from typing import Any, Mapping

PC3_TARGETS = (
    "place_table", "make_wood_pickaxe", "collect_stone",
    "make_stone_pickaxe", "collect_iron",
)
ARMS = {
    "C": PC3_TARGETS,
    "P1": ("make_wood_pickaxe", "place_table", "collect_stone", "make_stone_pickaxe", "collect_iron"),
    "P2": ("place_table", "collect_stone", "make_wood_pickaxe", "make_stone_pickaxe", "collect_iron"),
    "P3": ("place_table", "make_wood_pickaxe", "make_stone_pickaxe", "collect_stone", "collect_iron"),
    "P4": ("place_table", "make_wood_pickaxe", "collect_stone", "collect_iron", "make_stone_pickaxe"),
}
FORMAL_ARMS = {
    "C": ARMS["C"],
    "P-mid": ARMS["P3"],
    "P-late": ARMS["P4"],
    "G0": None,
}


def validate_config(config: Mapping[str, Any]) -> None:
    """Reject silent drift in quantities that define the scientific endpoint."""
    if config.get("schema") != "alpagd-pc3-long-horizon/v1":
        raise ValueError("PC-3 schema drift")
    if tuple(config.get("targets", ())) != PC3_TARGETS:
        raise ValueError("PC-3 target/order drift")
    if config.get("episode_length") != 20_000 or config.get("target_window") != 1_000:
        raise ValueError("PC-3 horizon drift")
    handoff = config.get("handoff", {})
    expected_handoff = {
        "collect_wood_completed": True, "wood_exactly": 4,
        "forbidden_inventory_nonzero": ["table", "wood_pickaxe", "stone", "stone_pickaxe", "iron"],
        "targets_unfinished": list(PC3_TARGETS), "terminal": False,
        "fresh_replay_per_arm": True, "snapshot_restore": False,
        "equality": ["observation_array", "semantic_array", "inventory", "achievement_counts",
                     "player_position", "player_facing", "environment_time", "health", "terminal", "environment_rng"],
    }
    if handoff != expected_handoff:
        raise ValueError("PC-3 handoff contract drift")
    stage = config.get("stage_p", {})
    if (stage.get("worlds") != 8 or stage.get("arms") != ["C", "P1", "P2", "P3", "P4", "G0"]
            or stage.get("snapshots") != [5_000, 10_000]
            or stage.get("correct_10k_min") != 8 or stage.get("correct_5k_min") != 6
            or stage.get("permuted_must_not_complete_e") is not True
            or stage.get("permuted_prefix_depths") != {"P1": 0, "P2": 1, "P3": 2, "P4": 3}
            or stage.get("missing_prerequisite_burns_full_window") is not True
            or stage.get("role") != "preflight_only"):
        raise ValueError("PC-3 Stage-P drift")
    learned = config.get("learned_controller", {})
    if learned.get("controller_seeds") != [2026081701, 2026081702, 2026081703, 2026081704]:
        raise ValueError("PC-3 controller seed drift")
    if (learned.get("demos_per_target") != 64 or learned.get("matched_base_states_per_pair") != 64
            or learned.get("expert_demo_branches_per_base") != ["designated", "wrong"]
            or learned.get("expert_trajectories_total") != 640
            or learned.get("both_pair_targets_planner_feasible") is not True
            or learned.get("demo_horizon") != 1_000
            or learned.get("bc_updates") != 30_000 or learned.get("dagger_rounds") != 2
            or learned.get("dagger_rollouts_per_controller_pair_branch_round") != 16
            or learned.get("dagger_branch_roles") != 10
            or learned.get("dagger_updates_per_round") != 10_000
            or learned.get("early_stop") is not False):
        raise ValueError("PC-3 acquisition drift")
    if learned.get("trainable_prefixes") != ["enc.", "linear.", "side_encoder.", "goal_fusion.", "pi_head."]:
        raise ValueError("PC-3 trainable allowlist drift")
    if learned.get("vf_participates") is not False:
        raise ValueError("PC-3 vf exclusion drift")
    if learned.get("policy_inputs") != ["pixels", "target_onehot_22", "achieved_22", "normalized_target_age"]:
        raise ValueError("PC-3 input boundary drift")
    if learned.get("forbidden_policy_inputs") != ["graph", "arm", "prefix_depth", "full_map", "privileged_inventory"]:
        raise ValueError("PC-3 privileged input boundary drift")
    if learned.get("age_normalization") != "min(age,1000)/1000":
        raise ValueError("PC-3 age normalization drift")
    paired = config.get("paired_targets", {})
    if paired != {
        "place_table": "place_plant", "make_wood_pickaxe": "make_wood_sword",
        "collect_stone": "collect_coal", "make_stone_pickaxe": "make_stone_sword",
        "collect_iron": "collect_coal",
    }:
        raise ValueError("PC-3 paired-target mapping drift")
    gates = config.get("gates", {})
    if gates != {
        "gate1": {"heldout_states_per_target": 16, "streams": 2, "per_target_min": 26, "total_min": 140},
        "gate2": {"matched_states_per_pair": 8, "streams": 2,
                  "correct_own_target_min": 13, "wrong_own_target_min": 13,
                  "per_target_delta_min": 0.25, "macro_delta_min": 0.40, "none_negative": True},
        "gate3": {"worlds": 12, "streams": 2, "e_min": 16},
        "controllers_required": 3, "selection": "smallest_three_passing_seeds",
    }:
        raise ValueError("PC-3 gate drift")
    formal = config.get("formal", {})
    if (formal.get("worlds") != 40 or formal.get("rows") != 960 or formal.get("streams") != 2
            or formal.get("world_disjoint_from") != ["stage_p", "demonstrations", "dagger", "gates"]
            or formal.get("snapshots") != [5_000, 10_000]
            or formal.get("snapshot_5k_is_same_10k_trajectory") is not True
            or formal.get("invalid_row_replacement") is not False
            or formal.get("primary") != "E_by_10k"
            or formal.get("action_sampling") != "categorical_temperature_1"
            or formal.get("rng_key") != ["controller_seed", "world_seed", "stream", "global_step"]
            or formal.get("rng_key_excludes_arm") is not True
            or formal.get("arms") != ["C", "P-mid", "P-late", "G0"]
            or formal.get("linear_timeout_holds_frontier") is not True
            or formal.get("g0_timeout_redraws") is not True
            or formal.get("p_mid_role") != "prefix_depth_mechanism_diagnostic"):
        raise ValueError("PC-3 formal design drift")
    if FORMAL_ARMS != {
        "C": PC3_TARGETS,
        "P-mid": ("place_table", "make_wood_pickaxe", "make_stone_pickaxe", "collect_stone", "collect_iron"),
        "P-late": ("place_table", "make_wood_pickaxe", "collect_stone", "collect_iron", "make_stone_pickaxe"),
        "G0": None,
    }:
        raise RuntimeError("PC-3 internal formal arm drift")
    confirm = formal.get("confirmatory", {})
    expected_confirm = {
        "correct_min": 0.60, "correct_minus_p_late_min": 0.25,
        "correct_minus_g0_min": 0.20, "world_clustered_ci95_lower_positive": True,
        "paired_tests": "Holm_p_lt_0.05", "controllers_positive_min": 2,
        "controller_effect_floor": -0.10,
        "world_aggregation": "mean_3_controllers_x_2_streams_per_arm_world",
        "contrasts": ["C-P-late", "C-G0"],
        "bootstrap": {"method": "percentile_world_resample", "draws": 10_000, "ci": 0.95,
                      "seeds": {"C-P-late": 2026081711, "C-G0": 2026081712}},
        "paired_test": {"method": "one_sided_paired_sign_flip_mc", "draws": 100_000,
                        "seeds": {"C-P-late": 2026081713, "C-G0": 2026081714},
                        "p_formula": "(1+count(null_mean>=observed))/100001",
                        "zero_differences_unchanged": True},
        "holm_family": ["C-P-late", "C-G0"], "holm_strict_thresholds": [0.025, 0.05],
        "controller_direction_aggregation": "40_worlds_x_2_streams",
        "excluded_from_confirmatory_family": ["P-mid", "5k"],
    }
    if confirm != expected_confirm:
        raise ValueError("PC-3 confirmatory drift")
    if config.get("replication") != {
        "backend": "WSL", "evaluation_only": True, "retrain": False,
        "same_weights_config_worlds": True, "requires_supervisor_go": True,
    }:
        raise ValueError("PC-3 replication boundary drift")
