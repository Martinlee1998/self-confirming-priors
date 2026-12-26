"""CPU-only real handoff selection for the fixed-contrast 100-world input.

The selector is policy/result blind.  It follows the existing formal
``ordered_candidates`` order, tries a real ``plan_prefix`` then fresh
``replay_prefix`` for each candidate, records HandoffError candidates as
mechanically ineligible, and writes the first 100 qualified worlds once.
Any other exception is a technical fatal rather than an eligibility result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Sequence

from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import (
    HandoffError,
    plan_prefix,
    replay_prefix,
)


WORLD_LOWER = 1_180_001
WORLD_UPPER = 1_189_999
WORLD_COUNT = 100
SCHEMA = "pc3-v10-real-fixed-contrast-worlds/v1"
WORLD_ORDER_DOMAIN = "pc3-v10/formal-world-order"
WORLD_SELECTION_SEED = 2026081931


class WorldSelectorError(RuntimeError):
    pass


def _ordered_candidates() -> tuple[int, ...]:
    """The existing frozen formal order, reproduced without a bank receipt.

    The remote real-runtime source deliberately excludes the formal package.
    This is the exact compact-JSON ordering key from its
    ``world_bank.ordered_candidates`` implementation.  It is used only to
    order candidate execution; no digest is retained or emitted per world.
    """

    def key(seed: int) -> tuple[str, int]:
        compact = json.dumps(
            [WORLD_ORDER_DOMAIN, WORLD_SELECTION_SEED, seed],
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("ascii")
        return hashlib.sha256(compact).hexdigest(), seed

    return tuple(sorted(range(WORLD_LOWER, WORLD_UPPER + 1), key=key))


def _mechanical_failure_reasons(handoff: object) -> list[str]:
    """Check only public handoff mechanics; no policy or outcome is touched."""

    view = handoff.view
    inventory = handoff.inventory
    achievements = handoff.achievements
    targets = (
        "place_table", "make_wood_pickaxe", "collect_stone",
        "make_stone_pickaxe", "collect_iron",
    )
    forbidden = ("table", "wood_pickaxe", "stone", "stone_pickaxe", "iron")
    static_iron = any(
        str(view.cell((x, y))[0]).lower() == "iron"
        for x in range(view.world_area()[0])
        for y in range(view.world_area()[1])
    )
    position = tuple(map(int, view.player_position()))
    local_materials = {
        str(view.cell((position[0] + dx, position[1] + dy))[0]).lower()
        for dx in range(-4, 5)
        for dy in range(-3, 4)
    }
    checks = {
        "wood_not_exactly_four": int(inventory.get("wood", 0)) == 4,
        "collect_wood_missing": int(achievements.get("collect_wood", 0)) > 0,
        "designated_target_already_completed": all(
            int(achievements.get(target, 0)) == 0 for target in targets
        ),
        "forbidden_inventory_nonzero": all(
            int(inventory.get(name, 0)) == 0 for name in forbidden
        ),
        "handoff_terminal": not bool(handoff.terminal),
        "static_iron_missing": static_iron,
        "initial_local_iron_present": "iron" not in local_materials,
    }
    return [reason for reason, passed in checks.items() if not passed]


def _atomic_json(value: dict[str, object], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, output)


def select_worlds(*, output: Path) -> dict[str, object]:
    qualified: list[int] = []
    ineligible: list[dict[str, object]] = []
    examined = 0
    for seed in _ordered_candidates():
        if len(qualified) == WORLD_COUNT:
            break
        examined += 1
        handoff = None
        try:
            prefix = plan_prefix(seed)
            handoff = replay_prefix(seed, prefix, ordinal=0)
            reasons = _mechanical_failure_reasons(handoff)
            if not reasons:
                qualified.append(int(seed))
            else:
                ineligible.append({"world_seed": int(seed), "reason": "; ".join(reasons)})
        except HandoffError as exc:
            ineligible.append({
                "world_seed": int(seed),
                "reason": str(exc) or type(exc).__name__,
            })
        except Exception as exc:
            raise WorldSelectorError(
                f"technical fatal while selecting candidate {seed}: {type(exc).__name__}: {exc}"
            ) from exc
        finally:
            if handoff is not None:
                handoff.close()
        if examined % 25 == 0:
            print(json.dumps({
                "status": "WORLD_SELECTOR_PROGRESS",
                "examined": examined,
                "qualified": len(qualified),
                "mechanically_ineligible": len(ineligible),
            }, sort_keys=True), flush=True)
    if len(qualified) != WORLD_COUNT:
        raise WorldSelectorError(
            f"only {len(qualified)}/{WORLD_COUNT} real mechanically qualified worlds"
        )
    result: dict[str, object] = {
        "schema": SCHEMA,
        "role": "policy_and_result_blind_real_handoff_selector",
        "namespace": [WORLD_LOWER, WORLD_UPPER],
        "candidate_order": "pc3-v10/formal-world-order",
        "qualification": "real_plan_prefix_then_fresh_replay_prefix",
        "worlds": qualified,
        "examined": examined,
        "qualified": len(qualified),
        "mechanically_ineligible": ineligible,
    }
    _atomic_json(result, output)
    return {
        "status": "FIXED_CONTRAST_WORLDS_SELECTED",
        "examined": examined,
        "qualified": len(qualified),
        "mechanically_ineligible": len(ineligible),
        "output": str(output),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = select_worlds(output=args.output)
    except Exception as exc:
        print(json.dumps({
            "status": "TECHNICAL_ERROR",
            "error_type": type(exc).__name__,
            "message": str(exc),
        }, sort_keys=True), flush=True)
        return 2
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
