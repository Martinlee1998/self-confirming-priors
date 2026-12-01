"""Real retained-prefix BC for the four PC3-v10 controller seeds.

This entrypoint is intentionally limited to the first actual BC stage.  It
uses the v9 public observable/teacher boundary and the v9 sequence chunk
kernel, but owns a v10 A--E tensorizer and float32 target-age treatment.  It
does not create a bank, evaluate outcomes, select controllers, or run DAgger
or PPO.

The first invocation uses ``--updates 1``.  Its checkpoint is the retained
prefix used by the later ``--updates 1000 --resume`` invocation; no model is
discarded or reinitialised between those commands.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from development_smoke import CorrectTrainingScheduler, DevelopmentLiveHandoff


CONTROLLER_SEEDS = (2_026_081_911, 2_026_081_912, 2_026_081_913, 2_026_081_914)
TARGET_ORDER = ("A", "B", "C", "D", "E")
TEACHER_TARGETS = {
    "A": "place_table",
    "B": "make_wood_pickaxe",
    "C": "collect_stone",
    "D": "make_stone_pickaxe",
    "E": "collect_iron",
}
DEVELOPMENT_NAMESPACE = "pc3-v10-real-bc-retained-prefix-20260820"
DEVELOPMENT_WORLD_BASE = 2_026_083_001
DEMONSTRATION_STEPS = 64
CHUNKS_PER_UPDATE = 8
BC_CHECKPOINT_UPDATES = 1_000
CHECKPOINT_SCHEMA = "pc3-v10-real-bc-checkpoint/v1"
CATALOG_SCHEMA = "pc3-v10-real-bc-catalog/v1"
DEFAULT_RETAINED_INDEX = Path(
    "${ORIGINAL_EXPERIMENTS_ROOT}/alpagd-pc3-v9-observation-consistent-20260818-r1/"
    "results/formal_20260810/pc3_v9_observation_consistent/"
    "pilot_bundle_inputs_20260818_r1/teacher_data/training_data_index.json"
)
DEFAULT_TEACHER_CATALOG = Path(
    "${ORIGINAL_EXPERIMENTS_ROOT}/pc3_v10_real_20260820/artifacts/teacher-catalog-dev-r1.pkl"
)


class RealBCError(RuntimeError):
    pass


def _load_r2_bc_identity():
    """Load the frozen r2 sampler identity without importing any fake runtime."""

    candidate = Path(__file__).with_name("training_spec.py")
    if candidate.is_file():
        module_name = "pc3_v10_real_r2_training_spec"
        loaded = sys.modules.get(module_name)
        if loaded is None:
            spec = importlib.util.spec_from_file_location(module_name, candidate)
            if spec is None or spec.loader is None:
                raise RealBCError("cannot load frozen r2 training sampler")
            loaded = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = loaded
            spec.loader.exec_module(loaded)
        return loaded.training_rng_identity
    from experiments.alpagd_rl.formal_20260810.pc3_v10_order_progress_runtime.training_spec import (
        training_rng_identity,
    )

    return training_rng_identity


def _move_to_device(values: Mapping[str, Any], device: Any) -> dict[str, Any]:
    return {name: value.to(device) for name, value in values.items()}


def _finite(*values: Any) -> bool:
    import torch

    return all(bool(torch.isfinite(value).all().item()) for value in values)


def _target_tensor(targets: Sequence[str]) -> np.ndarray:
    result = np.zeros((len(targets), 1, 5), dtype=np.float32)
    for index, target in enumerate(targets):
        result[index, 0, TARGET_ORDER.index(target)] = 1.0
    return result


def _tensorize_rows(
    rows: Sequence[Mapping[str, Any]], *, targets: Sequence[str], ages: Sequence[float],
    boundaries: Sequence[bool], labels: Sequence[int], episode_name: str,
) -> dict[str, Any]:
    """The thin A--E v10 tensorizer; all values originate at a public row."""

    import torch

    if not rows or not (len(rows) == len(targets) == len(ages) == len(boundaries) == len(labels)):
        raise RealBCError("retained demonstration rows are not aligned")
    pixels = np.stack([np.asarray(row["pixels"], dtype=np.uint8) for row in rows], axis=0)[:, None]
    values = {
        "pixels": torch.from_numpy(pixels),
        "hud16": torch.tensor([[tuple(row["inventory16"])] for row in rows], dtype=torch.float32),
        "achieved22": torch.tensor([[tuple(row["achieved22"])] for row in rows], dtype=torch.float32),
        "prev_action": torch.tensor([[int(row["prev_action"])] for row in rows], dtype=torch.long),
        "prev_observable_achievement_delta": torch.tensor(
            [[tuple(row["public_event22"])] for row in rows], dtype=torch.float32
        ),
        "ego_delta": torch.tensor([[tuple(row["ego_delta"])] for row in rows], dtype=torch.float32),
        "facing": torch.tensor([[tuple(row["facing"])] for row in rows], dtype=torch.float32),
        "episode_boundary": torch.tensor([[bool(value)] for value in boundaries], dtype=torch.bool),
        "target_onehot5": torch.from_numpy(_target_tensor(targets)),
        "normalized_target_age": torch.tensor(
            [[np.float32(value)] for value in ages], dtype=torch.float32
        ),
        "labels": torch.tensor([[int(action)] for action in labels], dtype=torch.long),
    }
    if not _finite(values["normalized_target_age"].float()):
        raise RealBCError(f"non-finite v10 target age in {episode_name}")
    return {"name": episode_name, "inputs": values, "length": len(rows)}


def _fixed_target_rows(rows: Sequence[Mapping[str, Any]], target: str, name: str) -> dict[str, Any]:
    scheduler = CorrectTrainingScheduler().activate(target)
    targets: list[str] = []
    ages: list[float] = []
    boundaries: list[bool] = []
    labels: list[int] = []
    for index, row in enumerate(rows):
        terminal = bool(row.get("terminal_after", row.get("terminated", False) or row.get("truncated", False)))
        targets.append(target)
        ages.append(scheduler.pre_action_target_age)
        boundaries.append(index == 0 or bool(row.get("episode_boundary", False)))
        labels.append(int(row["teacher_action"]))
        _ledger, scheduler = scheduler.action_transition(target, true_episode_terminal=terminal)
        if terminal:
            scheduler = scheduler.activate(target)
    return _tensorize_rows(rows, targets=targets, ages=ages, boundaries=boundaries, labels=labels, episode_name=name)


def _collect_live_trace(*, target: str | None, world_seed: int, name: str) -> dict[str, Any]:
    """Collect one retained actual teacher trajectory without outcome filtering."""

    from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.explore_teacher import (
        ObservationConsistentTeacher,
    )
    from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.live_adapter import (
        LiveObservableAdapter,
    )

    current = target or "A"
    scheduler = CorrectTrainingScheduler().activate(current)
    handoff = DevelopmentLiveHandoff(world_seed=int(world_seed))
    adapter = LiveObservableAdapter()
    teacher = ObservationConsistentTeacher()
    rows: list[dict[str, Any]] = []
    targets: list[str] = []
    ages: list[float] = []
    boundaries: list[bool] = []
    labels: list[int] = []
    previous_action = -1
    reset_ordinal = 0
    try:
        for _step in range(DEMONSTRATION_STEPS):
            observable = adapter.capture(handoff, prev_action=previous_action)
            decision = teacher.decide(observable, TEACHER_TARGETS[current])
            row = {
                "pixels": observable.pixels.copy(),
                "inventory16": observable.inventory16,
                "achieved22": observable.achieved22,
                "prev_action": observable.prev_action,
                "public_event22": observable.public_event22,
                "ego_delta": observable.ego_delta,
                "facing": observable.facing,
            }
            targets.append(current)
            ages.append(scheduler.pre_action_target_age)
            boundaries.append(previous_action == -1)
            labels.append(int(decision.action))
            _reward, terminal = handoff.step(int(decision.action))
            _ledger, scheduler = scheduler.action_transition(
                current, true_episode_terminal=terminal
            )
            rows.append(row)
            previous_action = int(decision.action)
            if target is None and handoff.achievements.get(TEACHER_TARGETS[current], 0) > 0:
                position = TARGET_ORDER.index(current)
                if position + 1 < len(TARGET_ORDER):
                    current = TARGET_ORDER[position + 1]
                    scheduler = scheduler.activate(current)
            if terminal:
                handoff.close()
                reset_ordinal += 1
                handoff = DevelopmentLiveHandoff(world_seed=int(world_seed), ordinal=reset_ordinal)
                adapter = LiveObservableAdapter()
                teacher = ObservationConsistentTeacher()
                previous_action = -1
                scheduler = scheduler.activate(current)
        return _tensorize_rows(rows, targets=targets, ages=ages, boundaries=boundaries, labels=labels, episode_name=name)
    finally:
        handoff.close()


def _load_retained_ce(index_path: Path) -> list[dict[str, Any]]:
    """Load every retained C/E attempt in its index order without outcome selection."""

    if not index_path.is_file():
        raise RealBCError(f"retained C/E index is unavailable: {index_path}")
    value = json.loads(index_path.read_text(encoding="utf-8"))
    episodes: list[dict[str, Any]] = []
    for number, entry in enumerate(value["attempts"]):
        artifact = index_path.parent / entry["artifact"]
        with artifact.open("rb") as handle:
            payload = pickle.load(handle)
        target_name = str(payload["provenance"]["target"])
        if target_name not in {"collect_stone", "collect_iron"}:
            raise RealBCError("retained teacher index escaped its C/E treatment")
        target = "C" if target_name == "collect_stone" else "E"
        episodes.append(_fixed_target_rows(payload["trajectory"], target, f"{target}-{number:03d}"))
    return episodes


def _tensorize_teacher_catalog_attempt(attempt: Mapping[str, Any], number: int) -> dict[str, Any]:
    rows = attempt["trajectory"]
    return _tensorize_rows(
        rows,
        targets=[str(row["current_target"]) for row in rows],
        ages=[float(row["normalized_target_age"]) for row in rows],
        boundaries=[bool(row["episode_boundary"]) for row in rows],
        labels=[int(row["teacher_action"]) for row in rows],
        episode_name=f"{attempt['attempt_kind']}-{number:03d}",
    )


def _build_catalog(*, catalog_path: Path, teacher_catalog: Path) -> Mapping[str, Any]:
    import torch
    from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.sequence import chunk_spans

    if catalog_path.is_file():
        return torch.load(catalog_path, map_location="cpu", weights_only=False)
    if not teacher_catalog.is_file():
        raise RealBCError(f"fixed real teacher catalog is unavailable: {teacher_catalog}")
    with teacher_catalog.open("rb") as handle:
        source = pickle.load(handle)
    # The catalog producer fixes attempt order.  All rows are retained, with
    # their pre-action v10 target/age/boundary treatment intact.
    episodes = [
        _tensorize_teacher_catalog_attempt(attempt, number)
        for number, attempt in enumerate(source["attempts"])
    ]
    chunks: list[tuple[int, Any]] = []
    for episode_index, episode in enumerate(episodes):
        for span in chunk_spans(int(episode["length"])):
            chunks.append((episode_index, span))
    if not chunks:
        raise RealBCError("real BC catalog contains no sequence chunks")
    result = {"schema": CATALOG_SCHEMA, "namespace": DEVELOPMENT_NAMESPACE, "episodes": episodes, "chunks": chunks}
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = catalog_path.with_name(catalog_path.name + ".tmp")
    torch.save(result, temporary)
    os.replace(temporary, catalog_path)
    return result


def _new_model_optimizer(*, controller_seed: int, device: Any) -> tuple[Any, Any]:
    import torch
    from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model import (
        TargetFreeRecurrentPolicy,
    )

    torch.manual_seed(int(controller_seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(controller_seed))
    model = TargetFreeRecurrentPolicy().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2.5e-4)
    return model, optimizer


def _optimizer_to_device(optimizer: Any, device: Any) -> None:
    import torch

    for state in optimizer.state.values():
        for key, value in tuple(state.items()):
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def _checkpoint_path(root: Path, controller_seed: int) -> Path:
    return root / f"controller_{controller_seed}" / "bc_latest.pt"


def _save_checkpoint(*, path: Path, controller_seed: int, completed_updates: int, model: Any, optimizer: Any) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save({
        "schema": CHECKPOINT_SCHEMA,
        "namespace": DEVELOPMENT_NAMESPACE,
        "controller_seed": int(controller_seed),
        "completed_updates": int(completed_updates),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, temporary)
    os.replace(temporary, path)


def _load_checkpoint(*, path: Path, controller_seed: int, model: Any, optimizer: Any, device: Any) -> int:
    import torch

    state = torch.load(path, map_location=device, weights_only=False)
    if state["schema"] != CHECKPOINT_SCHEMA or state["namespace"] != DEVELOPMENT_NAMESPACE or state["controller_seed"] != int(controller_seed):
        raise RealBCError("BC checkpoint belongs to a different retained prefix")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    _optimizer_to_device(optimizer, device)
    return int(state["completed_updates"])


def _sample_index(*, sampler: Any, controller_seed: int, update: int, lane: int, catalog_size: int) -> int:
    identity = sampler("pc3-v10/bc-sampling", controller_seed=int(controller_seed), update=int(update), lane=int(lane))
    return int.from_bytes(bytes.fromhex(identity)[:8], "big") % int(catalog_size)


def _train_controller(
    *, controller_seed: int, catalog: Mapping[str, Any], output_root: Path,
    target_updates: int, resume: bool, device: Any,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as functional
    from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.sequence import forward_training_chunk

    sampler = _load_r2_bc_identity()
    model, optimizer = _new_model_optimizer(controller_seed=controller_seed, device=device)
    checkpoint = _checkpoint_path(output_root, controller_seed)
    completed = _load_checkpoint(path=checkpoint, controller_seed=controller_seed, model=model, optimizer=optimizer, device=device) if resume and checkpoint.is_file() else 0
    if completed > int(target_updates):
        raise RealBCError("requested BC checkpoint precedes retained model progress")
    before = {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters()}
    started = time.perf_counter()
    finite = True
    max_grad = 0.0
    first_update_optimizer_progress = False
    chunks = catalog["chunks"]
    episodes = catalog["episodes"]
    model.train()
    for update in range(completed, int(target_updates)):
        optimizer.zero_grad(set_to_none=True)
        for lane in range(CHUNKS_PER_UPDATE):
            episode_index, span = chunks[_sample_index(
                sampler=sampler, controller_seed=controller_seed, update=update, lane=lane, catalog_size=len(chunks)
            )]
            episode = episodes[episode_index]
            tensors = dict(episode["inputs"])
            labels = tensors.pop("labels").to(device)
            result = forward_training_chunk(model, _move_to_device(tensors, device), span)
            label_slice = labels[span.loss_start:span.end]
            loss = functional.cross_entropy(
                result["policy_logits"].reshape(-1, 17), label_slice.reshape(-1)
            ) / CHUNKS_PER_UPDATE
            finite = finite and _finite(loss, result["policy_logits"], result["value"])
            if not finite:
                raise RealBCError(f"non-finite real BC tensor at controller {controller_seed}, update {update}")
            loss.backward()
        gradient = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if not math.isfinite(gradient):
            raise RealBCError(f"non-finite real BC gradient at controller {controller_seed}, update {update}")
        max_grad = max(max_grad, gradient)
        optimizer.step()
        first_update_optimizer_progress = first_update_optimizer_progress or bool(optimizer.state)
        if update + 1 == int(target_updates) or (update + 1) % BC_CHECKPOINT_UPDATES == 0:
            _save_checkpoint(path=checkpoint, controller_seed=controller_seed, completed_updates=update + 1, model=model, optimizer=optimizer)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    changed = sum(not torch.equal(before[name], parameter.detach().cpu()) for name, parameter in model.named_parameters())
    if int(target_updates) > completed and not changed:
        raise RealBCError("real Adam BC prefix did not change any model parameter")
    return {
        "controller_seed": controller_seed,
        "completed_updates": int(target_updates),
        "updates_this_invocation": int(target_updates) - completed,
        "chunks_per_update": CHUNKS_PER_UPDATE,
        "finite": finite,
        "changed_parameter_count": changed,
        "optimizer_progressed": first_update_optimizer_progress,
        "maximum_grad_norm": max_grad,
        "elapsed_seconds": elapsed,
        "updates_per_second": (int(target_updates) - completed) / elapsed if elapsed else 0.0,
        "checkpoint": str(checkpoint),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--teacher-catalog", type=Path, default=DEFAULT_TEACHER_CATALOG)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--controllers", nargs="*", type=int, default=list(CONTROLLER_SEEDS))
    args = parser.parse_args(argv)
    if args.updates < 1 or any(seed not in CONTROLLER_SEEDS for seed in args.controllers):
        raise SystemExit("updates and controller seeds must follow the frozen BC prefix")
    import torch
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this real BC entrypoint")
    try:
        catalog = _build_catalog(catalog_path=args.output_root / "retained_catalog.pt", teacher_catalog=args.teacher_catalog)
        result = [
            _train_controller(
                controller_seed=seed, catalog=catalog, output_root=args.output_root,
                target_updates=args.updates, resume=args.resume, device=device,
            )
            for seed in args.controllers
        ]
    except Exception as exc:
        print(json.dumps({"status": "ERROR", "error_type": type(exc).__name__, "message": str(exc)}), flush=True)
        return 2
    print(json.dumps({
        "status": "BC_OK", "namespace": DEVELOPMENT_NAMESPACE,
        "catalog_episodes": len(catalog["episodes"]), "catalog_chunks": len(catalog["chunks"]),
        "results": result,
    }, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
