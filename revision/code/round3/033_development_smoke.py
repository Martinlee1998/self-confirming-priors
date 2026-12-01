"""One-world real Crafter and Torch smoke for the PC3-v10 runtime boundary.

This is intentionally separate from the frozen zero-world runtime.  It uses a
development-only controller/world pair, creates no bank or outcome artifact,
and retains only a short local checkpoint needed to prove a fresh-process
replay and continuation path.

Run from a source tree that provides the v9 observable/policy modules::

    python development_smoke.py --checkpoint /tmp/pc3-v10-dev.pt
    python development_smoke.py --resume --checkpoint /tmp/pc3-v10-dev.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


# These values are explicitly outside the formal 1,180,001..1,189,999 world
# namespace and outside the four frozen controller seeds.
DEVELOPMENT_NAMESPACE = "pc3-v10-real-development-smoke-20260820"
DEVELOPMENT_CONTROLLER_SEED = 2_026_082_001
DEVELOPMENT_WORLD_SEED = 2_026_082_101
FORMAL_WORLD_LOWER = 1_180_001
FORMAL_WORLD_UPPER = 1_189_999
TARGET = "A"
TARGET_INDEX = 0
ROLLOUT_ACTIONS = 256
CONTINUATION_ACTIONS = 16
UPDATE_TAIL_ACTIONS = 32
DEVELOPMENT_EPISODE_LENGTH = 512
CHECKPOINT_SCHEMA = "pc3-v10-real-development-smoke/v1"


class DevelopmentSmokeError(RuntimeError):
    """The real smoke did not complete a required live-runtime invariant."""


@dataclass(frozen=True)
class CorrectTrainingScheduler:
    """The v10 target-age state machine, kept free of legacy age constants."""

    target: str | None = None
    window_actions: int = 0
    target_age_actions: int = 0

    def __post_init__(self) -> None:
        if self.target not in {None, "A", "B", "C", "D", "E"}:
            raise ValueError("target must be A-E or None")
        if type(self.window_actions) is not int or not 0 <= self.window_actions <= 1000:
            raise ValueError("window action count must be exact and bounded")
        if type(self.target_age_actions) is not int or self.target_age_actions < 0:
            raise ValueError("target age count must be a non-negative exact int")
        if self.target is None and (self.window_actions or self.target_age_actions):
            raise ValueError("inactive scheduler cannot retain counters")

    @property
    def pre_action_target_age(self) -> float:
        # This packing is intentional: inputs to the Torch policy are v10
        # float32 target ages, not a legacy integer-derived normalization.
        return struct.unpack("!f", struct.pack("!f", min(self.target_age_actions, 1000) / 1000.0))[0]

    def activate(self, actual_target: str) -> "CorrectTrainingScheduler":
        if actual_target not in {"A", "B", "C", "D", "E"}:
            raise ValueError("actual target must be A-E")
        return self if self.target == actual_target else CorrectTrainingScheduler(actual_target, 0, 0)

    def action_transition(
        self, actual_target: str, *, true_episode_terminal: bool = False
    ) -> tuple["CorrectTrainingScheduler", "CorrectTrainingScheduler"]:
        state = self.activate(actual_target)
        if state.window_actions == 1000:
            state = CorrectTrainingScheduler(actual_target, 0, state.target_age_actions)
        ledger = CorrectTrainingScheduler(
            actual_target, state.window_actions + 1, state.target_age_actions + 1
        )
        if true_episode_terminal:
            return ledger, CorrectTrainingScheduler()
        if ledger.window_actions == 1000:
            return ledger, CorrectTrainingScheduler(actual_target, 0, ledger.target_age_actions)
        return ledger, ledger


def _assert_development_identity() -> None:
    if FORMAL_WORLD_LOWER <= DEVELOPMENT_WORLD_SEED <= FORMAL_WORLD_UPPER:
        raise DevelopmentSmokeError("development world overlaps the formal namespace")
    if DEVELOPMENT_CONTROLLER_SEED in {2_026_081_911, 2_026_081_912, 2_026_081_913, 2_026_081_914}:
        raise DevelopmentSmokeError("development controller overlaps a formal controller")


class DevelopmentLiveHandoff:
    """One real, fresh Crafter environment exposed only through public state.

    The underlying environment remains private here.  ``LiveObservableAdapter``
    receives exactly the v9 handoff surface: ``view``, ``achievements``, and
    ``observation()``.  This smoke refuses an in-rollout replacement so it
    stays a one-world exercise.
    """

    def __init__(self, *, world_seed: int, ordinal: int = 0) -> None:
        import crafter
        from experiments.alpagd_rl.formal_20260810.q0_state_bank.builder import PublicCrafterAdapter
        from experiments.alpagd_rl.formal_20260810.q0_state_bank.planner import PinnedCrafterMechanicsView
        from experiments.alpagd_rl.formal_20260810.training.environment_contract import make_formal_env

        self.world_seed = int(world_seed)
        raw = make_formal_env(
            crafter.Env, seed=self.world_seed, length=DEVELOPMENT_EPISODE_LENGTH
        )
        self._env = PublicCrafterAdapter(raw)
        self._env.bind_factory_ordinal(int(ordinal))
        self._observation = np.asarray(self._env.reset(), dtype=np.uint8).copy()
        self.view = PinnedCrafterMechanicsView(self._env._env)
        self.achievements: dict[str, int] = {}
        self.terminal = False
        self.actions = 0
        self._refresh_public_state()

    def _refresh_public_state(self) -> None:
        self.achievements = {
            str(name): int(count)
            for name, count in self.view.achievement_counts().items()
        }

    def observation(self) -> np.ndarray:
        return self._observation.copy()

    def step(self, action: int) -> tuple[float, bool]:
        if self.terminal:
            raise DevelopmentSmokeError("one-world smoke cannot step a terminal environment")
        observation, reward, done, _info = self._env.step(int(action))
        self._observation = np.asarray(observation, dtype=np.uint8).copy()
        self.terminal = bool(done)
        self.actions += 1
        self._refresh_public_state()
        return float(reward), bool(done)

    def close(self) -> None:
        self._env.close()


def _torch_policy():
    import torch
    from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model import (
        TargetFreeRecurrentPolicy,
    )

    return torch, TargetFreeRecurrentPolicy


def _input_batch(
    steps: Sequence[Any],
    ages: Sequence[float],
    boundaries: Sequence[bool],
    *,
    device: Any,
) -> dict[str, Any]:
    """Convert only ``ObservableStep`` fields into a [T, 1, ...] policy batch."""

    import torch

    if not steps or len(steps) != len(ages) or len(steps) != len(boundaries):
        raise DevelopmentSmokeError("input batch requires aligned nonempty public trajectory rows")
    pixels = np.stack([step.pixels for step in steps], axis=0)[:, None, :, :, :]
    hud = np.asarray([step.inventory16 for step in steps], dtype=np.float32)[:, None, :]
    achieved = np.asarray([step.achieved22 for step in steps], dtype=np.float32)[:, None, :]
    event = np.asarray([step.public_event22 for step in steps], dtype=np.float32)[:, None, :]
    ego = np.asarray([step.ego_delta for step in steps], dtype=np.float32)[:, None, :]
    facing = np.asarray([step.facing for step in steps], dtype=np.float32)[:, None, :]
    previous_action = np.asarray([step.prev_action for step in steps], dtype=np.int64)[:, None]
    boundary = np.asarray(boundaries, dtype=np.bool_)[:, None]
    target = np.zeros((len(steps), 1, 5), dtype=np.float32)
    target[:, :, TARGET_INDEX] = 1.0
    age = np.asarray(ages, dtype=np.float32)[:, None]
    arrays = {
        "pixels": pixels,
        "hud16": hud,
        "achieved22": achieved,
        "prev_action": previous_action,
        "prev_observable_achievement_delta": event,
        "ego_delta": ego,
        "facing": facing,
        "episode_boundary": boundary,
        "target_onehot5": target,
        "normalized_target_age": age,
    }
    return {name: torch.from_numpy(array).to(device) for name, array in arrays.items()}


def _finite(*values: Any) -> bool:
    import torch

    return all(bool(torch.isfinite(value).all().item()) for value in values)


def _observable_record(step: Any) -> dict[str, Any]:
    """One un-hashed public replay probe stored with the disposable checkpoint."""

    return {
        "pixels": np.asarray(step.pixels, dtype=np.uint8).copy(),
        "inventory16": tuple(map(int, step.inventory16)),
        "facing": tuple(map(int, step.facing)),
        "achieved22": tuple(map(int, step.achieved22)),
        "public_event22": tuple(map(int, step.public_event22)),
        "prev_action": int(step.prev_action),
        "ego_delta": tuple(map(int, step.ego_delta)),
        "terminated": bool(step.terminated),
        "truncated": bool(step.truncated),
        "cells": tuple(
            (int(cell.dx), int(cell.dy), cell.material, cell.object_name)
            for cell in step.local_semantic_crop
        ),
    }


def _same_observable(step: Any, expected: Mapping[str, Any]) -> bool:
    return (
        np.array_equal(step.pixels, expected["pixels"])
        and tuple(map(int, step.inventory16)) == tuple(expected["inventory16"])
        and tuple(map(int, step.facing)) == tuple(expected["facing"])
        and tuple(map(int, step.achieved22)) == tuple(expected["achieved22"])
        and tuple(map(int, step.public_event22)) == tuple(expected["public_event22"])
        and int(step.prev_action) == int(expected["prev_action"])
        and tuple(map(int, step.ego_delta)) == tuple(expected["ego_delta"])
        and bool(step.terminated) == bool(expected["terminated"])
        and bool(step.truncated) == bool(expected["truncated"])
        and tuple((int(cell.dx), int(cell.dy), cell.material, cell.object_name) for cell in step.local_semantic_crop)
        == tuple(expected["cells"])
    )


def _scheduler_record(scheduler: CorrectTrainingScheduler) -> dict[str, Any]:
    return {
        "target": scheduler.target,
        "window_actions": scheduler.window_actions,
        "target_age_actions": scheduler.target_age_actions,
    }


def _restore_scheduler(record: Mapping[str, Any]) -> CorrectTrainingScheduler:
    required = {"target", "window_actions", "target_age_actions"}
    if set(record) != required:
        raise DevelopmentSmokeError("checkpoint scheduler schema drift")
    return CorrectTrainingScheduler(
        record["target"], int(record["window_actions"]), int(record["target_age_actions"])
    )


def _returns_from_rewards(rewards: Iterable[float], *, device: Any) -> Any:
    import torch

    result: list[float] = []
    carry = 0.0
    for reward in reversed(list(rewards)):
        carry = float(reward) + 0.99 * carry
        result.append(carry)
    return torch.tensor(list(reversed(result)), dtype=torch.float32, device=device)[:, None]


def _optimizer_to_device(optimizer: Any, device: Any) -> None:
    """Torch preserves optimizer state, but loaded state tensors may be CPU-side."""

    import torch

    for state in optimizer.state.values():
        for key, value in tuple(state.items()):
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def _new_model_and_optimizer(*, device: Any) -> tuple[Any, Any, Any]:
    torch, policy_cls = _torch_policy()
    torch.manual_seed(DEVELOPMENT_CONTROLLER_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(DEVELOPMENT_CONTROLLER_SEED)
    model = policy_cls().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2.5e-4)
    generator = torch.Generator(device=device)
    generator.manual_seed(DEVELOPMENT_CONTROLLER_SEED + 1)
    return model, optimizer, generator


def run_initial(*, checkpoint: Path, device_name: str) -> dict[str, Any]:
    """Collect 256 real actions, apply one Adam update, and persist a dev checkpoint."""

    _assert_development_identity()
    torch, _policy_cls = _torch_policy()
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise DevelopmentSmokeError("requested CUDA but no CUDA device is available")
    model, optimizer, generator = _new_model_and_optimizer(device=device)
    from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.live_adapter import (
        LiveObservableAdapter,
    )

    handoff = DevelopmentLiveHandoff(world_seed=DEVELOPMENT_WORLD_SEED)
    adapter = LiveObservableAdapter()
    scheduler = CorrectTrainingScheduler().activate(TARGET)
    hidden = model.initial_hidden(1, device=device)
    previous_action = -1
    public_steps: list[Any] = []
    ages: list[float] = []
    actions: list[int] = []
    rewards: list[float] = []
    boundaries: list[bool] = []
    terminals: list[bool] = []
    reset_count = 0
    update_hidden = None
    finite_forward = True
    carried_hidden_verified = False
    try:
        with torch.inference_mode():
            for index in range(ROLLOUT_ACTIONS):
                if handoff.terminal:
                    raise DevelopmentSmokeError("terminal environment was not replaced before a rollout step")
                if index == ROLLOUT_ACTIONS - UPDATE_TAIL_ACTIONS:
                    update_hidden = hidden.detach().cpu().clone()
                observable = adapter.capture(handoff, prev_action=previous_action)
                age = scheduler.pre_action_target_age
                boundary = previous_action == -1
                batch = _input_batch([observable], [age], [boundary], device=device)
                output = model(**batch, hidden=hidden)
                if index and not boundary:
                    carried_hidden_verified = carried_hidden_verified or bool(
                        torch.allclose(output["hidden_before_step"][0, 0], hidden[0])
                    )
                logits = output["policy_logits"][0, 0]
                probabilities = logits.softmax(-1)
                action = int(torch.multinomial(probabilities, 1, generator=generator).item())
                finite_forward = finite_forward and _finite(
                    logits, output["value"], output["final_hidden"], probabilities
                )
                hidden = output["final_hidden"]
                reward, done = handoff.step(action)
                _post_action, scheduler = scheduler.action_transition(
                    TARGET, true_episode_terminal=done
                )
                public_steps.append(observable)
                ages.append(age)
                actions.append(action)
                rewards.append(reward)
                boundaries.append(boundary)
                terminals.append(done)
                previous_action = action
                if done:
                    # The one development world is recreated fresh at the
                    # same seed.  Both adapter and GRU state reset only here.
                    handoff.close()
                    reset_count += 1
                    handoff = DevelopmentLiveHandoff(
                        world_seed=DEVELOPMENT_WORLD_SEED, ordinal=reset_count
                    )
                    adapter = LiveObservableAdapter()
                    hidden = model.initial_hidden(1, device=device)
                    previous_action = -1
                    scheduler = scheduler.activate(TARGET)
        if update_hidden is None:
            raise DevelopmentSmokeError("update-tail hidden state was not captured")
        if not carried_hidden_verified:
            raise DevelopmentSmokeError("no live nonterminal GRU carry was observed")
        pending_observable = adapter.capture(handoff, prev_action=previous_action)

        # Re-run a real contiguous tail through the actual policy and perform a
        # single Adam update.  The loss uses actual sampled actions/rewards;
        # keeping it short makes this a smoke rather than a formal train run.
        tail_steps = public_steps[-UPDATE_TAIL_ACTIONS:]
        tail_ages = ages[-UPDATE_TAIL_ACTIONS:]
        tail_boundaries = boundaries[-UPDATE_TAIL_ACTIONS:]
        tail_actions = torch.tensor(actions[-UPDATE_TAIL_ACTIONS:], dtype=torch.long, device=device)[:, None]
        tail_returns = _returns_from_rewards(rewards[-UPDATE_TAIL_ACTIONS:], device=device)
        model.train()
        before = {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters()}
        output = model(
            **_input_batch(tail_steps, tail_ages, tail_boundaries, device=device),
            hidden=update_hidden.to(device),
        )
        log_probabilities = output["policy_logits"].log_softmax(-1)
        selected_log_probabilities = log_probabilities.gather(-1, tail_actions[..., None]).squeeze(-1)
        advantages = tail_returns - output["value"].detach()
        policy_loss = -(selected_log_probabilities * advantages).mean()
        value_loss = (output["value"] - tail_returns).square().mean()
        entropy = -(output["policy_logits"].softmax(-1) * log_probabilities).sum(-1).mean()
        loss = policy_loss + 0.5 * value_loss - 0.001 * entropy
        if not _finite(loss, policy_loss, value_loss, entropy):
            raise DevelopmentSmokeError("non-finite actual rollout loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if not math.isfinite(gradient_norm):
            raise DevelopmentSmokeError("non-finite Adam gradient")
        optimizer.step()
        changed_parameters = sum(
            not torch.equal(before[name], parameter.detach().cpu())
            for name, parameter in model.named_parameters()
        )
        if not changed_parameters:
            raise DevelopmentSmokeError("Adam update did not change any policy parameter")
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        payload = {
            "schema": CHECKPOINT_SCHEMA,
            "namespace": DEVELOPMENT_NAMESPACE,
            "controller_seed": DEVELOPMENT_CONTROLLER_SEED,
            "world_seed": DEVELOPMENT_WORLD_SEED,
            "target": TARGET,
            "rollout_actions": ROLLOUT_ACTIONS,
            "actions": actions,
            "terminals": terminals,
            "boundaries": boundaries,
            "reset_count": reset_count,
            "hidden": hidden.detach().cpu(),
            "scheduler": _scheduler_record(scheduler),
            "previous_action": previous_action,
            "pending_observable": _observable_record(pending_observable),
            "action_generator_state": generator.get_state().cpu(),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        }
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint.with_name(checkpoint.name + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, checkpoint)
        return {
            "status": "INITIAL_OK",
            "namespace": DEVELOPMENT_NAMESPACE,
            "controller_seed": DEVELOPMENT_CONTROLLER_SEED,
            "world_seed": DEVELOPMENT_WORLD_SEED,
            "actual_env_steps": len(actions),
            "true_terminal_resets": reset_count,
            "optimizer_steps": 1,
            "changed_parameter_count": changed_parameters,
            "loss_finite": True,
            "forward_finite": finite_forward,
            "gradient_norm": gradient_norm,
            "hidden_carry_verified": carried_hidden_verified,
            "pixels_shape": list(public_steps[0].pixels.shape),
            "policy_logits_shape": list(output["policy_logits"].shape),
            "checkpoint": str(checkpoint),
        }
    finally:
        handoff.close()


def _load_checkpoint(*, checkpoint: Path, device: Any) -> Mapping[str, Any]:
    import torch

    if not checkpoint.is_file():
        raise DevelopmentSmokeError(f"development checkpoint is absent: {checkpoint}")
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    required = {
        "schema", "namespace", "controller_seed", "world_seed", "target", "rollout_actions",
        "actions", "terminals", "boundaries", "reset_count", "hidden", "scheduler", "previous_action", "pending_observable",
        "action_generator_state", "model_state", "optimizer_state",
    }
    if not isinstance(payload, Mapping) or set(payload) != required:
        raise DevelopmentSmokeError("development checkpoint schema mismatch")
    if (
        payload["schema"] != CHECKPOINT_SCHEMA
        or payload["namespace"] != DEVELOPMENT_NAMESPACE
        or payload["controller_seed"] != DEVELOPMENT_CONTROLLER_SEED
        or payload["world_seed"] != DEVELOPMENT_WORLD_SEED
        or payload["target"] != TARGET
        or payload["rollout_actions"] != ROLLOUT_ACTIONS
        or len(payload["actions"]) != ROLLOUT_ACTIONS
        or len(payload["terminals"]) != ROLLOUT_ACTIONS
        or len(payload["boundaries"]) != ROLLOUT_ACTIONS
        or type(payload["reset_count"]) is not int
        or payload["reset_count"] < 0
    ):
        raise DevelopmentSmokeError("development checkpoint identity mismatch")
    if any(type(action) is not int or not 0 <= action < 17 for action in payload["actions"]):
        raise DevelopmentSmokeError("checkpoint action prefix is invalid")
    if any(type(value) is not bool for value in payload["terminals"] + payload["boundaries"]):
        raise DevelopmentSmokeError("checkpoint episode markers are invalid")
    if int(sum(payload["terminals"])) != payload["reset_count"]:
        raise DevelopmentSmokeError("checkpoint reset count disagrees with terminal markers")
    return payload


def run_resume(*, checkpoint: Path, device_name: str) -> dict[str, Any]:
    """Fresh-process recovery: replay real actions, restore state, and take 16 more."""

    _assert_development_identity()
    torch, _policy_cls = _torch_policy()
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise DevelopmentSmokeError("requested CUDA but no CUDA device is available")
    payload = _load_checkpoint(checkpoint=checkpoint, device=device)
    model, optimizer, generator = _new_model_and_optimizer(device=device)
    model.load_state_dict(payload["model_state"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state"])
    _optimizer_to_device(optimizer, device)
    # CUDA generators accept their serialized state as a CPU ByteTensor.  The
    # checkpoint itself is loaded onto the model device, so move only this RNG
    # payload back to CPU before restoring it.
    generator.set_state(payload["action_generator_state"].cpu())
    scheduler = _restore_scheduler(payload["scheduler"])
    if scheduler.target != TARGET:
        raise DevelopmentSmokeError("checkpoint resumed under the wrong target")
    hidden = payload["hidden"].to(device)
    if tuple(hidden.shape) != (1, model.hidden_dim) or not _finite(hidden):
        raise DevelopmentSmokeError("checkpoint hidden state is incompatible with the policy")
    from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.live_adapter import (
        LiveObservableAdapter,
    )

    handoff = DevelopmentLiveHandoff(world_seed=DEVELOPMENT_WORLD_SEED)
    adapter = LiveObservableAdapter()
    previous_action = -1
    try:
        # This is an actual fresh reset followed by the action prefix, not an
        # environment pickle.  Capture every state through the live adapter.
        replay_resets = 0
        for index, (action, expected_done, expected_boundary) in enumerate(
            zip(payload["actions"], payload["terminals"], payload["boundaries"])
        ):
            if handoff.terminal:
                raise DevelopmentSmokeError("checkpoint prefix retained a terminal environment")
            if bool(previous_action == -1) != expected_boundary:
                raise DevelopmentSmokeError("fresh replay episode boundary diverged")
            _ = adapter.capture(handoff, prev_action=previous_action)
            _reward, done = handoff.step(int(action))
            if bool(done) != expected_done:
                raise DevelopmentSmokeError("fresh real environment terminal boundary diverged")
            previous_action = int(action)
            if done:
                handoff.close()
                replay_resets += 1
                handoff = DevelopmentLiveHandoff(
                    world_seed=DEVELOPMENT_WORLD_SEED, ordinal=replay_resets
                )
                adapter = LiveObservableAdapter()
                previous_action = -1
        if replay_resets != payload["reset_count"]:
            raise DevelopmentSmokeError("fresh replay reset count diverged")
        replayed_pending = adapter.capture(handoff, prev_action=previous_action)
        if not _same_observable(replayed_pending, payload["pending_observable"]):
            raise DevelopmentSmokeError("fresh real environment replay observable diverged")
        if previous_action != int(payload["previous_action"]):
            raise DevelopmentSmokeError("fresh real environment replay action boundary diverged")

        model.eval()
        finite_forward = True
        carried_hidden_verified = False
        continuation_rewards: list[float] = []
        continuation_resets = 0
        for index in range(CONTINUATION_ACTIONS):
            observable = replayed_pending if index == 0 else adapter.capture(
                handoff, prev_action=previous_action
            )
            boundary = previous_action == -1
            batch = _input_batch([observable], [scheduler.pre_action_target_age], [boundary], device=device)
            with torch.inference_mode():
                output = model(**batch, hidden=hidden)
                if index and not boundary:
                    carried_hidden_verified = carried_hidden_verified or bool(
                        torch.allclose(output["hidden_before_step"][0, 0], hidden[0])
                    )
                logits = output["policy_logits"][0, 0]
                probabilities = logits.softmax(-1)
                action = int(torch.multinomial(probabilities, 1, generator=generator).item())
                finite_forward = finite_forward and _finite(
                    logits, output["value"], output["final_hidden"], probabilities
                )
                hidden = output["final_hidden"]
            reward, done = handoff.step(action)
            _post_action, scheduler = scheduler.action_transition(TARGET, true_episode_terminal=done)
            continuation_rewards.append(reward)
            previous_action = action
            if done:
                handoff.close()
                continuation_resets += 1
                handoff = DevelopmentLiveHandoff(
                    world_seed=DEVELOPMENT_WORLD_SEED,
                    ordinal=payload["reset_count"] + continuation_resets,
                )
                adapter = LiveObservableAdapter()
                hidden = model.initial_hidden(1, device=device)
                previous_action = -1
                scheduler = scheduler.activate(TARGET)
        if not carried_hidden_verified:
            raise DevelopmentSmokeError("no nonterminal GRU carry occurred during continuation")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return {
            "status": "RESUME_OK",
            "namespace": DEVELOPMENT_NAMESPACE,
            "world_seed": DEVELOPMENT_WORLD_SEED,
            "replayed_env_steps": ROLLOUT_ACTIONS,
            "continuation_env_steps": CONTINUATION_ACTIONS,
            "true_terminal_resets_during_continuation": continuation_resets,
            "replay_observable_equal": True,
            "forward_finite": finite_forward,
            "hidden_carry_verified": carried_hidden_verified,
            "scheduler_target_age_actions": scheduler.target_age_actions,
            "continuation_reward_sum": float(sum(continuation_rewards)),
            "pixels_shape": list(replayed_pending.pixels.shape),
        }
    finally:
        handoff.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="fresh-process checkpoint continuation")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    try:
        result = (
            run_resume(checkpoint=args.checkpoint, device_name=args.device)
            if args.resume
            else run_initial(checkpoint=args.checkpoint, device_name=args.device)
        )
    except Exception as exc:
        print(json.dumps({"status": "ERROR", "error_type": type(exc).__name__, "message": str(exc)}), flush=True)
        return 2
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
