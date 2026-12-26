"""Access the 22-achievement controllers by corpus, fit and update count."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

CODE = Path(__file__).resolve().parent
ENTRIES = json.loads((CODE / "native_weights.json").read_text(encoding="utf8"))
ORDER = tuple("""collect_coal collect_diamond collect_drink collect_iron collect_sapling
collect_stone collect_wood defeat_skeleton defeat_zombie eat_cow eat_plant
make_iron_pickaxe make_iron_sword make_stone_pickaxe make_stone_sword
make_wood_pickaxe make_wood_sword place_furnace place_plant place_stone
place_table wake_up""".split())


def load(archive, key, device="cpu"):
    """Return a frozen policy and target names; leave five-head models untouched."""
    import torch
    spec = ENTRIES[key]
    with ZipFile(archive) as z:
        item = key if key in z.namelist() else spec["member"]
        if z.getinfo(item).file_size > 20_000_000:
            raise ValueError(f"Wrong weight file size: {item}")
        data = z.read(item)
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"Unexpected weights for {key}")
    ck = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    fit = int(key.split("/")[0].split("_")[-1])
    updates = 4000 if "controller_" in key else int(Path(key).stem.split("_")[-1])
    if ck["seed"] != fit or ck["completed_updates"] != updates or tuple(ck["target_order"]) != ORDER:
        raise ValueError(f"Wrong training run or target list: {key}")
    path = CODE / "experiments/alpagd_rl/formal_20260810/pc3_v9_observation_consistent/model.py"
    definition = importlib.util.spec_from_file_location("native_model",path)
    mod = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(mod)
    mod.OPTION_COUNT = len(ORDER)
    model = mod.TargetFreeRecurrentPolicy()
    model.load_state_dict(ck["model"], strict=True)
    return model.eval().requires_grad_(False).to(device), ORDER


def check(archive):
    import torch
    torch.set_num_threads(1)
    n = len(ORDER)
    for key in ENTRIES:
        model, _ = load(archive, key)
        with torch.inference_mode():
            y = model(pixels=torch.zeros(1,n,64,64,3,dtype=torch.uint8),
                      hud16=torch.zeros(1,n,16), achieved22=torch.zeros(1,n,n),
                      prev_action=torch.full((1,n),-1,dtype=torch.long),
                      prev_observable_achievement_delta=torch.zeros(1,n,n),
                      ego_delta=torch.zeros(1,n,2), facing=torch.ones(1,n,2),
                      episode_boundary=torch.ones(1,n,dtype=torch.bool),
                      target_onehot5=torch.eye(n)[None],normalized_target_age=torch.zeros(1,n))
        logits = y["policy_logits"]
        if logits.shape != (1,n,17) or not torch.isfinite(logits).all():
            raise ValueError(f"Invalid policy output: {key}")
        print(key, "22 heads OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    check(parser.parse_args().archive)
