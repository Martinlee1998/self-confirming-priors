"""Install and load the six frozen five-target policies (no training state)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

CODE = Path(__file__).resolve().parent
DEFAULT = Path(os.environ.get("PC3_CHECKPOINT_DIR", CODE.parent / "checkpoints"))
TARGETS = ["place_table", "make_wood_pickaxe", "collect_stone", "make_stone_pickaxe", "collect_iron"]
POLICIES = {
    2026081911: ("canonical_original_PPO", "e65b13e40d46685139507d8e7cb5a7a1ea4d0936ce12692b17eeccfa0a53d677"),
    2026081912: ("canonical_original_PPO", "e41f74a8516f65f011b6e669e8695ca96061345c4e375a4cb99d7316005d1301"),
    2026081913: ("canonical_original_PPO", "4f8ce5287c49097da235e3af276cf4405d96b0a7915fc25b15f8e72748287bc4"),
    2026081914: ("canonical_original_PPO", "98fbf406dea146e4e12068a08a9ba64aab3fe154479e49e163f2fafccc5711a0"),
    29001101: ("canonical_fullmap_teacher_BC4000", "520dadba1c9f72a665c1bdf5f71e5ff2b6eeef09d1050e7d9e438f834bcd3832"),
    29001102: ("canonical_fullmap_teacher_BC4000", "c52c77bcd725a9d4a56870dde971e17ff26b4368a125b882116fc076cf4d11cc"),
}


def check_file(blob, actor):
    if hashlib.sha256(blob).hexdigest() != POLICIES[actor][1]:
        raise ValueError(f"File does not match the frozen export for {actor}")


def install(source, dest):
    """Accept either the full timeout archive or its six-file subset."""
    with ZipFile(source) as z:
        for actor in POLICIES:
            filename = f"{actor}_behavior_weights.pt"
            hits = [i for i in z.infolist() if Path(i.filename).name == filename]
            if len(hits) != 1 or hits[0].file_size > 20_000_000:
                raise ValueError(f"Expected one released model: {filename}")
            target = dest / f"controller_{actor}" / "behavior_weights.pt"
            if target.exists():
                check_file(target.read_bytes(), actor)
            else:
                raw = z.read(hits[0])
                check_file(raw, actor)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as f:
                    f.write(raw)
            print(f"{actor}: {target}")


def load(path, actor, device="cpu", *, require_ppo=False):
    from io import BytesIO
    import torch
    from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model import TargetFreeRecurrentPolicy

    role, _ = POLICIES[actor]
    if require_ppo and role != "canonical_original_PPO":
        raise ValueError("The original studies require a final PPO controller")
    raw = Path(path).read_bytes()
    check_file(raw, actor)
    ck = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    if (ck["format"] != "MEND-five-target-behavior-weights-v1" or ck["actor"] != actor
            or ck["role"] != role or ck["target_order"] != TARGETS):
        raise ValueError(f"Unexpected policy identity or head ordering for {actor}")
    net = TargetFreeRecurrentPolicy()
    net.load_state_dict(ck["state_dict"], strict=True)
    if not all(torch.isfinite(t).all() for t in net.parameters()):
        raise ValueError("Non-finite controller weights")
    return net.requires_grad_(False).to(device).eval()


def check_logits(dest):
    import torch

    ref = json.loads((CODE / "cpu_logits_reference.json").read_text(encoding="utf8"))
    t, b, _ = ref["shape"]
    ix = torch.arange(t*b)
    a = (torch.arange(t*b*22).reshape(t,b,22) % 7 == 0).float()
    inputs = dict(pixels=(torch.arange(t*b*64*64*3)%251).reshape(t,b,64,64,3).byte(),
                  hud16=(torch.arange(t*b*16)%8).reshape(t,b,16).float(), achieved22=a,
                  prev_action=(ix%17-1).reshape(t,b), prev_observable_achievement_delta=a*.25,
                  ego_delta=torch.zeros(t,b,2), facing=torch.ones(t,b,2),
                  episode_boundary=(ix<b).reshape(t,b),
                  target_onehot5=torch.eye(5)[ix%5].reshape(t,b,5),
                  normalized_target_age=(ix/1000).reshape(t,b))
    if [x["actor"] for x in ref["actors"]] != list(POLICIES):
        raise ValueError("Reference panel does not match the six exports")
    for row in ref["actors"]:
        actor = row["actor"]
        model = load(dest / f"controller_{actor}" / "behavior_weights.pt", actor)
        with torch.inference_mode():
            logits = model(**inputs)["policy_logits"]
        expected = torch.tensor(row["logits"], dtype=logits.dtype).reshape(ref["shape"])
        torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)
        print(actor, "max abs logit error", (logits-expected).abs().max().item())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--directory", type=Path, default=DEFAULT)
    cli.add_argument("--check", action="store_true", help="Compare CPU logits to the original full checkpoints")
    args = cli.parse_args()
    if not (args.archive or args.check):
        cli.error("Specify --archive and/or --check")
    if args.archive:
        install(args.archive, args.directory)
    if args.check:
        check_logits(args.directory)
