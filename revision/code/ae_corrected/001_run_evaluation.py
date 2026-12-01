"""Run the fixed independent-proposal comparison with the verified A engine."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent / "type_increment"
sys.path.insert(0, str(ENGINE))

from engine import FITS, R2, e, model, receipt, torch
from prefetch_pool import CachedPool
from persistent import EffectiveGraph

spec = importlib.util.spec_from_file_location("verified_type_pipeline", ENGINE / "run.py")
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def proposal(slot):
    data = read(HERE / "parsed" / f"{slot}.json")
    raw, soft = {}, set()
    for row in data["edge_priors"]:
        a, b = row["from_achievement"], row["to_achievement"]
        probability = row["prior_probability"]
        assert a != b and a in e.IDX and b in e.IDX and (a, b) not in raw
        assert 0 <= probability <= 1
        raw[a, b] = probability
        if row["edge_type"] == "soft_facilitator":
            soft.add((a, b))
    full = {(a, b): raw.get((a, b), .01) for a in e.TARGETS for b in e.TARGETS if a != b}
    projected = {pair: (.01 if pair in soft else value) for pair, value in full.items()}
    return full, projected, soft


def main():
    parser = ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engineering", type=Path, required=True)
    parser.add_argument("--cache-engineering", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    plan = read(HERE / "request_plan.json")
    cohort = read(HERE / "analysis.json")
    assert plan["planned_slots"] == cohort["planned_slots"] == 12 and cohort["complete"]
    expected_ids = [str(i) if model_name == "deepseek-flash" else f"pro_{i}"
                    for model_name, i in plan["dispatch_order"]]
    assert [s["id"] for s in cohort["slots"]] == expected_ids
    slots = tuple(s["id"] for s in cohort["slots"] if s["eligible"])
    assert set(p.stem for p in (HERE / "parsed").glob("*.json")) == set(slots)
    assert all(read(HERE / "parsed" / f'{s["id"]}.json') == s["parsed_prior"]
               for s in cohort["slots"] if s["eligible"])
    cfg = plan["evaluation"]
    assert cfg["fits"] == list(FITS) and cfg["snapshots"] == [64]
    assert cfg["arms"] == ["projected:fixed", "projected:N_paired", "projected:ES_paired",
                           "projected:type_witness", "persistent_soft:N_witness"]
    assert (e.HORIZON, e.WINDOW, e.DECISIONS) == tuple(cfg["caps"][k] for k in
                                                    ("native_steps", "target_window", "decisions"))
    assert cfg["acquisition_worlds"] == 64 and cfg["evaluation_worlds"] == 128
    locked = dict(
        fits=list(FITS), fixed_proposal_slots=list(slots), caps=cfg["caps"],
        streams=[dict(id=0, acquisition_first=cfg["acquisition_first"], evaluation_first=cfg["evaluation_first"])],
        acquisition_worlds=64, evaluation_worlds=128, snapshots=[64],
        batched_max_worlds=192, coalesce_ms=2.0,
        arms={"projected": ["fixed", "N_paired", "ES_paired", "type_witness"],
              "persistent_soft": ["N_witness"]},
        physical_episodes={"acquisition": len(slots) * 512,
                           "evaluation": len(slots) * 1280, "total": len(slots) * 1792},
        original_twelve_slot_plan_sha256=pipeline.sha(HERE / "request_plan.json"),
        primary=cfg["primary"], all_slots=[{k: s[k] for k in ("id", "status", "eligible", "exclusions")}
                                        for s in cohort["slots"]],
    )
    lock_path = HERE / "evaluation_lock.json"
    if lock_path.exists():
        assert read(lock_path) == locked
    else:
        receipt(lock_path, locked)
    engineering = read(args.engineering)
    assert engineering["engineering_only"] and engineering["trajectory_exact_matches"] == 24
    assert engineering["persistent_gate_KAT"]["passed"]
    cache_engineering = read(args.cache_engineering)
    assert cache_engineering["engineering_only"] and cache_engineering["trajectories_exact"] == 120
    pipeline.SLOTS = slots
    pipeline.proposal = proposal
    pipeline.proposal_data = {slot: proposal(slot) for slot in slots}
    checks = 0
    for slot, (_, projected, soft) in pipeline.proposal_data.items():
        numeric = e.new_graph(projected)
        effective = EffectiveGraph(numeric, soft)
        for i, j in itertools.product(range(e.NODES), repeat=2):
            assert numeric.probability(i, j) == effective.probability(i, j)
            checks += 1
    out = args.out.resolve()
    assert out.parent == HERE and out.name.startswith("formal")
    if not args.run:
        print(json.dumps(dict(preflight=True, valid_proposals=len(slots),
                              initial_effective_probability_checks=checks,
                              planned_episodes=locked["physical_episodes"])), flush=True)
        return
    contract = dict(
        lock_sha256=pipeline.sha(lock_path), engineering_sha256=pipeline.sha(args.engineering),
        cache_engineering_sha256=pipeline.sha(args.cache_engineering),
        reset_backend="private native reset clones, LRU192 per worker; all E episodes",
        source_sha256={str(p.relative_to(HERE.parent)): pipeline.sha(p) for p in
                       (Path(__file__), ENGINE / "run.py", ENGINE / "shared_rollout.py",
                        ENGINE / "engine.py", ENGINE / "persistent.py", ENGINE / "prefetch_pool.py",
                        ENGINE / "reset_cache.py")},
        proposal_sha256={s: pipeline.sha(HERE / "parsed" / f"{s}.json") for s in slots},
        initial_effective_probability_checks=checks,
    )
    if (out / "contract.json").exists():
        assert read(out / "contract.json") == contract
    else:
        receipt(out / "contract.json", contract)
    if not slots:
        receipt(out / "complete.json", dict(no_eligible_proposals=True, acquisition=0, evaluation=0,
                                            planned_slots=12, wall_seconds=time.monotonic() - started))
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pool = CachedPool(args.workers, locked["batched_max_worlds"], max_reset_states=192)
    torch.cuda.set_per_process_memory_fraction(.24)
    reset_hashes = {}
    total = Counter()
    try:
        for fit in FITS:
            actor, digest = model(fit)
            checkpoint_receipt = out / f"checkpoint_{fit}.json"
            if checkpoint_receipt.exists():
                assert read(checkpoint_receipt) == {"sha256": digest}
            else:
                receipt(checkpoint_receipt, {"sha256": digest})
            total.update(pipeline.formal(out / str(fit), fit, actor, pool, locked, reset_hashes))
            del actor
        assert total["acquisition"] + total["evaluation"] == locked["physical_episodes"]["total"]
        assert len(reset_hashes) == 192
        receipt(out / "complete.json", dict(total, matched_world_keys=len(reset_hashes),
                                            wall_seconds=time.monotonic() - started))
    except BaseException:
        receipt(out / f"failed_{time.time_ns()}.json", dict(traceback=traceback.format_exc()))
        raise
    finally:
        pool.close()


if __name__ == "__main__":
    main()
