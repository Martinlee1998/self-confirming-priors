"""Load the 22 five-target training-sensitivity snapshots without training state.

From the repository root:
    python code/frozen_sensitivity.py --list
    python code/frozen_sensitivity.py --archive ../release_assets/Frozen_sensitivity_controllers.zip --check

Import ``load`` with code/ on the Python path, then use a complete model key,
for example ``independent/ABCDE/2026111801/ppo_0064``. A seed alone is ambiguous.
The original six five-target policies remain in frozen_five.py.
"""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

CODE = Path(__file__).resolve().parent
FORMAT = "MEND-five-target-sensitivity-weights-v1"
TARGETS = ("place_table", "make_wood_pickaxe", "collect_stone",
           "make_stone_pickaxe", "collect_iron")
IDENTITY_FIELDS = ("key", "panel", "course", "teacher_role", "seed", "stage",
                   "stage_unit", "stage_count", "training_maps", "source_checkpoint_sha256")


def manifest():
    value = json.loads((CODE / "sensitivity_weights.json").read_text(encoding="utf8"))
    if (value["schema"] != 1 or value["format"] != FORMAT
            or tuple(value["target_order"]) != TARGETS or len(value["models"]) != 22):
        raise ValueError("Unexpected sensitivity registry")
    return value


def make_model():
    from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model import TargetFreeRecurrentPolicy
    return TargetFreeRecurrentPolicy().eval().requires_grad_(False)


def fixture_inputs():
    """Two deterministic steps, with all five target heads selected each step."""
    import torch
    time, batch = 2, 5
    index = torch.arange(time * batch)
    achieved = (torch.arange(time * batch * 22).reshape(time, batch, 22) % 7 == 0).float()
    return dict(
        pixels=(torch.arange(time * batch * 64 * 64 * 3) % 251).reshape(time, batch, 64, 64, 3).byte(),
        hud16=(torch.arange(time * batch * 16) % 8).reshape(time, batch, 16).float(),
        achieved22=achieved, prev_action=(index % 17 - 1).reshape(time, batch),
        prev_observable_achievement_delta=achieved * .25,
        ego_delta=torch.zeros(time, batch, 2), facing=torch.ones(time, batch, 2),
        episode_boundary=(index < batch).reshape(time, batch),
        target_onehot5=torch.eye(5)[index % 5].reshape(time, batch, 5),
        normalized_target_age=(index / 1000).reshape(time, batch),
    )


def load(archive, key, device="cpu"):
    """Return a frozen policy and its ordered five target names.

    Only the public inference export is read. No pickle globals are allowlisted.
    The ZIP member, SHA-256, identity and complete state-dict keys are checked.
    """
    import torch
    registry = manifest()
    row = registry["models"][key]
    with ZipFile(archive) as source:
        hits = [item for item in source.infolist() if item.filename == row["member"]]
        if (len(hits) != 1 or hits[0].file_size != row["bytes"]
                or not 0 < hits[0].file_size < 20_000_000):
            raise ValueError(f"Unexpected model member: {key}")
        raw = source.read(hits[0])
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"Wrong exported weights: {key}")
    state = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    expected_fields = {"format", "target_order", "state_dict", *IDENTITY_FIELDS}
    if (set(state) != expected_fields or state["format"] != FORMAT
            or tuple(state["target_order"]) != TARGETS):
        raise ValueError(f"Unexpected export format: {key}")
    if any(state[field] != row[field] for field in IDENTITY_FIELDS):
        raise ValueError(f"Unexpected model identity: {key}")
    tensors = state["state_dict"]
    if (len(tensors) != row["tensor_count"]
            or not all(isinstance(t, torch.Tensor) and t.device.type == "cpu"
                       and torch.isfinite(t).all() for t in tensors.values())):
        raise ValueError(f"Invalid model tensors: {key}")
    model = make_model()
    model.load_state_dict(tensors, strict=True)
    return model.to(device).eval().requires_grad_(False), TARGETS


def check(archive):
    """CPU-only strict loads and comparison to retained source-checkpoint logits."""
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError("The check must run before any CUDA initialization")
    inputs = fixture_inputs()
    checked = []
    for key, row in manifest()["models"].items():
        model, labels = load(archive, key)
        with torch.inference_mode():
            outputs = model(**inputs)
        if labels != TARGETS or not all(torch.isfinite(t).all() for t in outputs.values()):
            raise ValueError(f"Invalid forward outputs: {key}")
        logits = outputs["policy_logits"]
        expected = torch.tensor(row["cpu_reference_logits"], dtype=logits.dtype).reshape(2, 5, 17)
        torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)
        error = (logits - expected).abs().max().item()
        print(f"{key}: strict load; five heads; max abs logit error {error:.8g}", flush=True)
        checked.append(error)
    assert len(checked) == 22 and not torch.cuda.is_initialized()
    print(json.dumps(dict(verified=True, models=len(checked), maximum_logit_error=max(checked),
                          threads=torch.get_num_threads(), cuda_initialized=False,
                          environment_resets=0, optimizer_steps=0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Print all 22 qualified model identities")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--check", action="store_true", help="Run single-threaded CPU inference checks")
    args = parser.parse_args()
    if not (args.list or args.check):
        parser.error("Specify --list and/or --check")
    if args.check and args.archive is None:
        parser.error("--check requires --archive")
    if args.list:
        for key, row in manifest()["models"].items():
            print(f"{key}\t{row['stage_count']} {row['stage_unit']}\t{row['description']}")
    if args.check:
        check(args.archive)
