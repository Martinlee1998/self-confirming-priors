"""Collect a small real Crafter teacher catalog for PC3-v10 development.

This development-only collector deliberately keeps successful and failed
attempts together.  It uses fixed contiguous non-formal world seeds, the v9
observation-consistent teacher, and the public observable handoff.  It is not
a gate and does not select worlds from outcomes.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiments.alpagd_rl.formal_20260810.oracle.frontier import (
    CANONICAL_ACHIEVEMENT_IDS,
)
from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import (
    plan_prefix,
    replay_prefix,
)
from experiments.alpagd_rl.formal_20260810.pc3_v5_iron_present.pair_runner import (
    _plan_base_actions,
    _replay_extended,
)
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.explore_teacher import (
    ObservationConsistentTeacher,
)
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.live_adapter import (
    LiveObservableAdapter,
)


SCHEMA = "pc3-v10-real-teacher-catalog-development/v1"
DEVELOPMENT_NAMESPACE = "pc3-v10-real-teacher-catalog-dev-20260823"
WORLD_SEEDS = tuple(range(2_026_082_301, 2_026_082_317))
TARGET_ITEMS = (
    ("A", "place_table"),
    ("B", "make_wood_pickaxe"),
    ("C", "collect_stone"),
    ("D", "make_stone_pickaxe"),
    ("E", "collect_iron"),
)
TARGET_INDEX = {name: index for index, (name, _target) in enumerate(TARGET_ITEMS)}
TARGET_CODE = {target: code for code, target in TARGET_ITEMS}
FULL_CHAIN_HORIZON = 10_000
OPTION_HORIZONS = {
    "place_table": 500,
    "make_wood_pickaxe": 500,
    "make_stone_pickaxe": 500,
}
FORMAL_WORLD_LOWER = 1_180_001
FORMAL_WORLD_UPPER = 1_189_999


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, sort_keys=True), flush=True)


def _post_achieved22(handoff: Any) -> tuple[int, ...]:
    return tuple(
        int(handoff.achievements.get(name, 0) > 0)
        for name in CANONICAL_ACHIEVEMENT_IDS
    )


def _public_row(
    observable: Any,
    decision: Any,
    *,
    target_code: str,
    target: str,
    target_age_actions: int,
    episode_boundary: bool,
    world_seed: int,
    stream: int,
    base_prefix_id: str,
) -> dict[str, Any]:
    return {
        "pixels": np.asarray(observable.pixels, dtype=np.uint8).copy(),
        "local_semantic_crop": tuple(
            (int(cell.dx), int(cell.dy), cell.material, cell.object_name)
            for cell in observable.local_semantic_crop
        ),
        "inventory16": tuple(map(int, observable.inventory16)),
        "facing": tuple(map(int, observable.facing)),
        "achieved22": tuple(map(int, observable.achieved22)),
        "public_event22": tuple(map(int, observable.public_event22)),
        "prev_action": int(observable.prev_action),
        "ego_delta": tuple(map(int, observable.ego_delta)),
        "terminated": bool(observable.terminated),
        "truncated": bool(observable.truncated),
        "teacher_action": int(decision.action),
        "teacher_reason": str(decision.reason),
        "imitation_weight": np.float32(1.0),
        "current_target": target_code,
        "current_target_name": target,
        "current_target_index": int(TARGET_INDEX[target_code]),
        "target_age_actions": int(target_age_actions),
        "normalized_target_age": np.float32(
            min(int(target_age_actions), 1000) / 1000.0
        ),
        "episode_boundary": bool(episode_boundary),
        "world_seed": int(world_seed),
        "stream": int(stream),
        "base_prefix_id": str(base_prefix_id),
    }


def _collect_target(
    handoff: Any,
    adapter: LiveObservableAdapter,
    teacher: ObservationConsistentTeacher,
    *,
    target_code: str,
    target: str,
    horizon: int,
    previous_action: int,
    episode_steps_before: int,
    world_seed: int,
    stream: int,
    base_prefix_id: str,
) -> tuple[dict[str, Any], int, list[dict[str, Any]]]:
    before = int(handoff.achievements.get(target, 0))
    rows: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    for target_age in range(int(horizon)):
        if bool(handoff.terminal):
            break
        observable = adapter.capture(handoff, prev_action=previous_action)
        decision = teacher.decide(observable, target)
        row = _public_row(
            observable,
            decision,
            target_code=target_code,
            target=target,
            target_age_actions=target_age,
            episode_boundary=(episode_steps_before + len(rows) == 0),
            world_seed=world_seed,
            stream=stream,
            base_prefix_id=base_prefix_id,
        )
        _observation, reward, _done, _info = handoff.step(int(decision.action))
        row["reward_after"] = np.float32(reward)
        row["achievement_after22"] = _post_achieved22(handoff)
        row["terminal_after"] = bool(handoff.terminal)
        rows.append(row)
        reasons[str(decision.reason)] += 1
        previous_action = int(decision.action)
        if int(handoff.achievements.get(target, 0)) > before:
            break
    after = int(handoff.achievements.get(target, 0))
    segment = {
        "target": target_code,
        "target_name": target,
        "steps": len(rows),
        "hit": bool(after > before),
        "own_before": before,
        "own_after": after,
        "terminal": bool(handoff.terminal),
        "top_teacher_reasons": reasons.most_common(8),
    }
    return segment, previous_action, rows


def _collect_full_chain(world_seed: int, *, stream: int = 0) -> dict[str, Any]:
    prefix = tuple(map(int, plan_prefix(world_seed)))
    base_prefix_id = f"{DEVELOPMENT_NAMESPACE}:exact4:{world_seed}:{stream}"
    handoff = replay_prefix(world_seed, prefix, ordinal=801 + stream)
    adapter = LiveObservableAdapter()
    teacher = ObservationConsistentTeacher()
    previous_action = -1
    trajectory: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    try:
        initial = {target: int(handoff.achievements.get(target, 0)) for _code, target in TARGET_ITEMS}
        for target_code, target in TARGET_ITEMS:
            remaining = FULL_CHAIN_HORIZON - len(trajectory)
            if remaining <= 0 or bool(handoff.terminal):
                break
            segment, previous_action, rows = _collect_target(
                handoff,
                adapter,
                teacher,
                target_code=target_code,
                target=target,
                horizon=remaining,
                previous_action=previous_action,
                episode_steps_before=len(trajectory),
                world_seed=world_seed,
                stream=stream,
                base_prefix_id=base_prefix_id,
            )
            trajectory.extend(rows)
            segments.append(segment)
            if not segment["hit"]:
                break
        final = {target: int(handoff.achievements.get(target, 0)) for _code, target in TARGET_ITEMS}
        return {
            "attempt_kind": "full_chain",
            "attempt_id": f"full_chain:{world_seed}:{stream}",
            "provenance": {
                "target": "full_chain",
                "world_seed": int(world_seed),
                "stream": int(stream),
            },
            "development_namespace": DEVELOPMENT_NAMESPACE,
            "world_seed": int(world_seed),
            "stream": int(stream),
            "base_prefix_id": base_prefix_id,
            "base_prefix_kind": "exact4",
            "base_prefix_actions": prefix,
            "exact4_prefix_length": len(prefix),
            "horizon": FULL_CHAIN_HORIZON,
            "scheduler": "direct_list_A_to_E_same_episode",
            "initial_AE_counts": initial,
            "final_AE_counts": final,
            "segments": segments,
            "success": bool(final["collect_iron"] > initial["collect_iron"]),
            "terminal_failure": bool(handoff.terminal and final["collect_iron"] == initial["collect_iron"]),
            "steps": len(trajectory),
            "trajectory": trajectory,
        }
    finally:
        handoff.close()


def _collect_base_option(world_seed: int, target: str, *, stream: int = 0) -> dict[str, Any]:
    target_code = TARGET_CODE[target]
    exact, prerequisites = _plan_base_actions(world_seed, target)
    exact = tuple(map(int, exact))
    prerequisites = tuple(map(int, prerequisites))
    full_prefix = exact + prerequisites
    base_prefix_id = f"{DEVELOPMENT_NAMESPACE}:option-{target_code}:{world_seed}:{stream}"
    handoff = _replay_extended(
        world_seed,
        full_prefix,
        len(exact),
        820 + TARGET_INDEX[target_code],
    )
    adapter = LiveObservableAdapter()
    teacher = ObservationConsistentTeacher()
    try:
        segment, _previous_action, trajectory = _collect_target(
            handoff,
            adapter,
            teacher,
            target_code=target_code,
            target=target,
            horizon=OPTION_HORIZONS[target],
            previous_action=-1,
            episode_steps_before=0,
            world_seed=world_seed,
            stream=stream,
            base_prefix_id=base_prefix_id,
        )
        return {
            "attempt_kind": "mechanical_base_option",
            "attempt_id": f"option-{target_code}:{world_seed}:{stream}",
            "provenance": {
                "target": target_code,
                "target_name": target,
                "world_seed": int(world_seed),
                "stream": int(stream),
            },
            "development_namespace": DEVELOPMENT_NAMESPACE,
            "world_seed": int(world_seed),
            "stream": int(stream),
            "base_prefix_id": base_prefix_id,
            "base_prefix_kind": f"exact4_plus_prerequisites_for_{target_code}",
            "base_prefix_actions": full_prefix,
            "exact4_prefix_length": len(exact),
            "prerequisite_prefix_length": len(prerequisites),
            "target": target_code,
            "target_name": target,
            "horizon": OPTION_HORIZONS[target],
            "segment": segment,
            "success": bool(segment["hit"]),
            "terminal_failure": bool(segment["terminal"] and not segment["hit"]),
            "steps": len(trajectory),
            "trajectory": trajectory,
        }
    finally:
        handoff.close()


def _summarize(attempts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    row_counts = Counter()
    hit_counts = Counter()
    kind_counts = Counter()
    successes = Counter()
    terminal_failures = Counter()
    for attempt in attempts:
        kind = str(attempt["attempt_kind"])
        kind_counts[kind] += 1
        successes[kind] += int(bool(attempt["success"]))
        terminal_failures[kind] += int(bool(attempt["terminal_failure"]))
        for row in attempt["trajectory"]:
            row_counts[str(row["current_target"])] += 1
        segments = attempt.get("segments") or (attempt.get("segment"),)
        for segment in segments:
            if segment is not None and segment["hit"]:
                hit_counts[str(segment["target"])] += 1
    return {
        "attempts_total": len(attempts),
        "attempts_by_kind": dict(sorted(kind_counts.items())),
        "successes_by_kind": dict(sorted(successes.items())),
        "terminal_failures_by_kind": dict(sorted(terminal_failures.items())),
        "rows_total": int(sum(row_counts.values())),
        "rows_by_target": {code: int(row_counts[code]) for code, _target in TARGET_ITEMS},
        "hits_by_target": {code: int(hit_counts[code]) for code, _target in TARGET_ITEMS},
    }


def collect_catalog() -> dict[str, Any]:
    if any(FORMAL_WORLD_LOWER <= seed <= FORMAL_WORLD_UPPER for seed in WORLD_SEEDS):
        raise RuntimeError("development seeds overlap the formal namespace")
    attempts: list[dict[str, Any]] = []
    for seed in WORLD_SEEDS:
        attempt = _collect_full_chain(seed)
        attempts.append(attempt)
        _emit(
            {
                "attempt_id": attempt["attempt_id"],
                "success": attempt["success"],
                "terminal_failure": attempt["terminal_failure"],
                "steps": attempt["steps"],
                "segments": [
                    {key: segment[key] for key in ("target", "steps", "hit", "terminal")}
                    for segment in attempt["segments"]
                ],
            }
        )
    for seed in WORLD_SEEDS[:4]:
        for target in ("place_table", "make_wood_pickaxe", "make_stone_pickaxe"):
            attempt = _collect_base_option(seed, target)
            attempts.append(attempt)
            _emit(
                {
                    "attempt_id": attempt["attempt_id"],
                    "success": attempt["success"],
                    "terminal_failure": attempt["terminal_failure"],
                    "steps": attempt["steps"],
                    "target": attempt["target"],
                }
            )
    summary = _summarize(attempts)
    return {
        "schema": SCHEMA,
        "development_namespace": DEVELOPMENT_NAMESPACE,
        "selection": "fixed_contiguous_nonformal_seeds_declared_before_outcomes",
        "world_seeds": WORLD_SEEDS,
        "full_chain_worlds": WORLD_SEEDS,
        "base_option_worlds": WORLD_SEEDS[:4],
        "stream": 0,
        "full_chain_horizon": FULL_CHAIN_HORIZON,
        "option_horizons": dict(OPTION_HORIZONS),
        "successes_and_failures_retained": True,
        "attempts": attempts,
        "summary": summary,
    }


def write_catalog(catalog: dict[str, Any], output: Path) -> None:
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + f".{os.getpid()}.tmp")
    with temporary.open("xb") as handle:
        pickle.dump(catalog, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, output)


def write_attempt_directory(catalog: dict[str, Any], directory: Path) -> Path:
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    index_rows = []
    for attempt in catalog["attempts"]:
        safe_id = str(attempt["attempt_id"]).replace(":", "_")
        artifact = directory / f"{safe_id}.pkl"
        temporary = artifact.with_suffix(artifact.suffix + f".{os.getpid()}.tmp")
        with temporary.open("xb") as handle:
            pickle.dump(attempt, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, artifact)
        index_rows.append(
            {
                "artifact": artifact.name,
                "attempt_id": attempt["attempt_id"],
                "attempt_kind": attempt["attempt_kind"],
                "provenance": attempt["provenance"],
                "steps": attempt["steps"],
                "success": attempt["success"],
                "terminal_failure": attempt["terminal_failure"],
            }
        )
    index = {
        "schema": "pc3-v10-real-teacher-catalog-development-index/v1",
        "development_namespace": catalog["development_namespace"],
        "successes_and_failures_retained": True,
        "attempts": index_rows,
        "summary": catalog["summary"],
    }
    index_path = directory / "index.json"
    temporary = index_path.with_suffix(index_path.suffix + f".{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(index, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, index_path)
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attempt-dir", type=Path)
    args = parser.parse_args()
    catalog = collect_catalog()
    write_catalog(catalog, args.output)
    attempt_dir = args.attempt_dir or args.output.with_name(args.output.stem + "_attempts")
    index_path = write_attempt_directory(catalog, attempt_dir)
    _emit(
        {
            "output": str(args.output.resolve()),
            "attempt_index": str(index_path),
            "summary": catalog["summary"],
        }
    )


if __name__ == "__main__":
    main()
