"""Fixed new-map O evaluation of both coverage fits and both locked references."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import time

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "teacher_label_panel"
spec = importlib.util.spec_from_file_location("previous_ordinary_transport", PREVIOUS / "evaluate_ordinary.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
np, torch, base = old.np, old.torch, old.base
SEEDS = (29001101, 29001102)
ROLES = ("extended", "reference")
CUTOFF = datetime(2026, 11, 18, 5, 10, tzinfo=timezone(timedelta(hours=8))).timestamp()


def expired(*unused):
    raise TimeoutError("Coverage-study fixed cutoff reached; incomplete endpoints are not promoted")


def load_models(device, smoke):
    models, initials, identities, versions, optimizer_audit = {}, {}, {}, {}, {}
    data = None if smoke else json.loads((HERE / "data/collection_complete.json").read_text())
    for seed in SEEDS:
        for role in ROLES:
            key = f"{seed}_{role}"
            model = old.TargetFreeRecurrentPolicy()
            if smoke:
                initials[key] = identities[key] = "unscored fixture"
            else:
                folder = (HERE if role == "extended" else PREVIOUS) / "models" / f"{seed}_strong"
                receipt = json.loads((folder / "complete.json").read_text())
                state = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=False)
                expected = 4000 if role == "extended" else 1000
                assert state["updates"] == receipt["updates"] == expected
                assert state["seed"] == seed and state["role"] == "strong" and state["parent"] is None
                assert state["initial_sha256"] == receipt["initial_sha256"]
                optimizer_states = state["optimizer"]["state"]
                assert len(optimizer_states) == 72
                assert all(int(value["step"]) == expected for value in optimizer_states.values())
                assert all(torch.isfinite(value).all() for value in state["model"].values())
                assert all(torch.isfinite(value[field]).all() for value in optimizer_states.values()
                           for field in ("exp_avg", "exp_avg_sq"))
                optimizer_audit[key] = dict(saved_updates=expected, Adam_states=72,
                                            all_Adam_steps_match=True, finite_weights_and_moments=True)
                if role == "extended":
                    assert state["public_inputs_sha256"] == receipt["public_inputs_sha256"] == data["public_inputs_sha256"]
                    assert state["sample_plan_sha256"] == receipt["sample_plan_sha256"]
                model.load_state_dict(state["model"], strict=True)
                initials[key] = state["initial_sha256"]
                with (folder / "checkpoint.pt").open("rb") as handle:
                    identities[key] = hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(handle.read()).hexdigest()
                del state
            model = model.eval().to(device)
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            models[key] = model
            versions[key] = tuple(parameter._version for parameter in model.parameters())
    if not smoke:
        for seed in SEEDS:
            assert initials[f"{seed}_extended"] == initials[f"{seed}_reference"]
        assert initials[f"{SEEDS[0]}_extended"] != initials[f"{SEEDS[1]}_extended"]
        old.save(HERE / "checkpoint_load_audit.json", dict(passed=True, models=optimizer_audit,
                 matched_initializations=True, distinct_seed_initializations=True))
    return models, initials, identities, versions


def main(smoke, device_name):
    if not smoke:
        if time.time() >= CUTOFF:
            expired()
        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, CUTOFF - time.time())
        assert device_name == "cuda"
        complete = json.loads((HERE / "training_complete.json").read_text())
        assert complete["cells"] == 2 and complete["updates_each"] == 4000 and complete["all_two_final"]
        assert (HERE / "O_smoke/paired_census.json").is_file()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.42)
    torch.manual_seed(31699091)
    if smoke:
        base.HORIZON = 16
    horizon = base.HORIZON
    folder = HERE / ("O_smoke" if smoke else "O_evaluation")
    models, initials, identities, versions = load_models(device, smoke)
    worlds = [31690015] if smoke else list(range(31700000, 31700064))
    rows = []
    started = time.monotonic()
    for world in worlds:
        path = folder / f"world_{world}.json"
        if path.exists():
            row = json.loads(path.read_text())
            assert row["world"] == world and row["smoke"] == smoke
            assert row["initializations"] == initials and row["final_checkpoints"] == identities
            rows.append(row)
            continue
        row = dict(world=world, smoke=smoke, scheduled=True, device=device_name,
                   initializations=initials, final_checkpoints=identities,
                   common_exclusion=None, checkpoint_arms={}, horizon=horizon)
        try:
            prefix, arms = old.open_arm_handoffs(world, tuple(models))
        except (old.PlannerError, old.HandoffError) as error:
            if not old.allowed_exclusion(error) or smoke:
                raise
            row["common_exclusion"] = dict(type=type(error).__name__, reason=str(error), before_policy=True)
        else:
            try:
                row["prefix_actions"] = list(prefix)
                generator = np.random.default_rng(np.random.SeedSequence([20261118, world, 317]))
                target_uniforms = generator.random(horizon + 1)
                action_uniforms = generator.random(horizon + 1)
                for key, model in models.items():
                    graph = base._initial_eval_graph("O")
                    before = graph.to_json()
                    handoff = arms[key]
                    assert handoff.inventory["wood"] == 4 and not any(base._achievement_state(handoff.achievements).values())
                    result = base._run_arm(model=model, handoff=handoff,
                        provider=base.v11.TargetProvider(graph, mutable=False), device=device,
                        target_uniforms=target_uniforms, action_uniforms=action_uniforms,
                        mode="O", world=world, es_history=None, selection_mode="ordinary")
                    assert graph.to_json() == before and not result["es_challenges"] and result["optimizer_steps"] == 0
                    assert versions[key] == tuple(parameter._version for parameter in model.parameters())
                    row["checkpoint_arms"][key] = result
            finally:
                for handoff in arms.values():
                    handoff.close()
        old.save(path, row)
        rows.append(row)
        print(world, "common no-start" if row["common_exclusion"] else "all four frozen arms", flush=True)
    old.save(folder / "result.json", dict(scored=not smoke, scheduled_worlds=len(worlds),
        scored_worlds=sum(row["common_exclusion"] is None for row in rows), roles=ROLES, seeds=SEEDS,
        initializations=initials, final_checkpoints=identities, horizon=horizon,
        provider="historical O, frozen ordinary", device=str(device), rng_tag=317,
        elapsed_seconds=time.monotonic()-started, cutoff_unix=CUTOFF))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    try:
        main(args.smoke, args.device)
    except Exception as error:
        old.save(HERE / ("O_smoke_failure.json" if args.smoke else "evaluation_failure.json"),
                 dict(type=type(error).__name__, message=str(error), time=time.time()))
        raise
