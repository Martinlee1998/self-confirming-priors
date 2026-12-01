"""Independent reductions from saved trajectories; no simulation or model imports."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def close(a, b):
    assert math.isclose(a, b, rel_tol=0, abs_tol=1e-10), (a, b)


def check_counts(before, after, hits, targets, witnesses=()):
    size = len(targets)
    idx = {name: i for i, name in enumerate(targets)}
    alpha, beta = [list(before[k]) for k in ("alpha", "beta")]
    assert len(alpha) == len(beta) == size * size
    live = {t: s for t, s in hits.items() if s is not None}
    for a, sa in live.items():
        for b, sb in live.items():
            if sa < sb:
                alpha[idx[a] * size + idx[b]] += 1
                beta[idx[b] * size + idx[a]] += 1
    for w in witnesses:
        a, b = w["edge"]
        assert a not in live and b in live
        index = idx[a] * size + idx[b]
        assert before["alpha"][index] / (before["alpha"][index] + before["beta"][index]) > .5
        assert w["beta_added"] in (0, 1)
        beta[index] += w["beta_added"]
    for expected, key in ((alpha, "alpha"), (beta, "beta")):
        for a, b in zip(expected, after[key]):
            close(a, b)


def native(folder):
    files = sorted(p for p in folder.glob("**/trajectories.jsonl.gz")
                   if "public_stage" not in p.relative_to(folder).parts)
    assert files, "No native records"
    groups = defaultdict(list)
    resets, keys, counts = {}, set(), defaultdict(int)
    for path in files:
        contract = read(path.parent / "start.json")
        targets = contract["target_order"]
        n = 0
        actions = 0
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                r = json.loads(line)
                key = (path.parent.name, r["condition"], r["fit"], r["stream"], r["arm"], r["phase"], r["seed"])
                assert key not in keys, key
                keys.add(key)
                hits = r["first_hit_steps"]
                assert r["coverage"] == len(hits)
                assert len(r["actions"]) == r["native_steps"] <= 1024
                assert all(0 <= a < 17 for a in r["actions"])
                assert all(0 < s <= r["native_steps"] for s in hits.values())
                fingerprint = (r["reset_state_sha256"], r["primitive_uniform_sha256"], r["decision_uniform_sha256"])
                assert resets.setdefault((r["stream"], r["seed"]), fingerprint) == fingerprint
                if r["phase"] == "acquisition":
                    check_counts(r["graph_start"], r["graph_end"], hits, targets, r["witnesses"])
                else:
                    assert r["graph_start"] == r["graph_end"]
                    assert not r["witnesses"] and not r["paired_commits"]
                    assert all(not d["probe"] for d in r["decisions"])
                g = (path.parent.name, r["condition"], r["fit"], r["stream"], r["arm"], r["phase"])
                groups[g].append({"seed": r["seed"], "cow": int("eat_cow" in hits),
                                  "table": int("place_table" in hits), "coverage": len(hits),
                                  "actions": r["native_steps"]})
                n += 1
                actions += r["native_steps"]
                counts[r["phase"]] += 1
        complete = read(path.parent / "complete.json")
        assert complete["episodes"] == n and complete["native_actions"] == actions
    summaries = []
    for k, rs in sorted(groups.items()):
        summaries.append(dict(key=k, n=len(rs), cow_hits=sum(r["cow"] for r in rs),
                              table_hits=sum(r["table"] for r in rs),
                              mean_coverage=mean(r["coverage"] for r in rs),
                              actions=sum(r["actions"] for r in rs)))
    return dict(passed=True, files=len(files), rows=len(keys), phase_rows=dict(counts),
                independent_alpha_beta_replay=True, paired_reset_and_uniform_fingerprints=True,
                frozen_graphs_unchanged=True, groups=summaries)


def matched(folder):
    files = sorted(folder.glob("*/P*_*/*.json"))
    files = [p for p in files if p.name.startswith(("acq_", "eval_"))]
    assert files, "No matched records"
    groups = defaultdict(list)
    start_ids, keys = {}, set()
    counts = defaultdict(int)
    for path in files:
        r = read(path)
        prior, controller, stream, seed = r["identity"]
        key = (prior, controller, stream, seed, r["phase"])
        assert key not in keys
        keys.add(key)
        assert start_ids.setdefault((prior, stream, seed), r["start_digest"]) == r["start_digest"]
        expected = {"N", "ES", "Random", "Uncertainty", "DI", "G", "U"}
        if r["phase"] == "eval":
            expected.add("SEA-A")
        assert set(r["arms"]) == expected
        assert "U" not in r["before"] and "U" not in r["after"]
        for arm, a in r["arms"].items():
            achieved = a["final_achievements"]
            depth = 0
            for t in "ABCDE":
                if not achieved[t]:
                    break
                depth += 1
            close(a["R"], depth / 5)
            close(a["Q"], sum(achieved.values()) / 5)
            assert a["E_hit"] == achieved["E"] and a["full_chain"] == (depth == 5)
            assert a["step_count"] == sum(a["target_action_counts"].values())
            assert a["optimizer_steps"] == 0
            assert 0 < a["step_count"] <= 10000
            if r["phase"] == "acq" and arm != "U":
                check_counts(r["before"][arm], r["after"][arm], a["first_hit_steps"], "ABCDE")
            elif r["phase"] == "eval":
                assert r["before"] == r["after"] and not a["updates"] and not a["challenges"]
            if arm == "U":
                assert not a["updates"] and not a["challenges"]
            groups[prior, controller, stream, r["phase"], arm].append((seed, a))
            counts[r["phase"]] += 1
    for k, rs in groups.items():
        assert len(rs) == (40 if k[3] == "acq" else 100), (k, len(rs))
    summary = []
    for k, rs in sorted(groups.items()):
        summary.append(dict(key=k, n=len(rs), mean_R=mean(a["R"] for _, a in rs),
                            mean_Q=mean(a["Q"] for _, a in rs), E_hits=sum(a["E_hit"] for _, a in rs),
                            actions=sum(a["step_count"] for _, a in rs)))
    contrasts = []
    for prior in ("P1", "P2"):
        arms = sorted({k[-1] for k in groups if k[0] == prior and k[3] == "eval"})
        for arm in arms:
            controller_delta = []
            for controller in range(2026081911, 2026081915):
                streams = []
                for s in (301, 302):
                    left = dict(groups[prior, controller, s, "eval", arm])
                    right = dict(groups[prior, controller, s, "eval", "N"])
                    assert set(left) == set(right)
                    streams.append(mean(left[w]["R"] - right[w]["R"] for w in left))
                controller_delta.append(mean(streams))
            contrasts.append(dict(prior=prior, arm=arm, mean_delta_R=mean(controller_delta),
                                  controller_delta_R=controller_delta))
    return dict(passed=True, rows=len(keys), phase_arm_rows=dict(counts),
                independent_alpha_beta_replay=True, common_start_fingerprints=True,
                frozen_graphs_unchanged=True, groups=summary, contrasts=contrasts)


def omission(folder):
    proposal = read(folder.parent.parent / "api_cohort/parsed/pro_2.json")
    targets = sorted(x["achievement_id"] for x in proposal["node_priors"])
    probabilities = {(x["from_achievement"], x["to_achievement"]): x["prior_probability"]
                     for x in proposal["edge_priors"]}
    base = dict(alpha=[10 * probabilities.get((a, b), .01) for a in targets for b in targets],
                beta=[10 * (1 - probabilities.get((a, b), .01)) for a in targets for b in targets])
    focal = targets.index("collect_stone") * 22 + targets.index("place_stone")
    groups = []
    total = 0
    for stream in (0, 1):
        graphs = read(folder / str(stream) / "graphs.json")
        current = {a: {k: v.copy() for k, v in base.items()} for a in ("N", "ES")}
        for phase in ("acquisition", "frozen"):
            rows = defaultdict(list)
            gates = {}
            with gzip.open(folder / str(stream) / (phase + ".jsonl.gz"), "rt") as f:
                for line in f:
                    r = json.loads(line)
                    assert r["stream"] == stream and r["mutable"] == (phase == "acquisition")
                    gate = (r["reset"], r["uniform_digest"])
                    assert gates.setdefault(r["seed"], gate) == gate
                    hits = {}
                    for step, (_, events, reward, done) in enumerate(r["trace"], 1):
                        for event in events:
                            assert event not in hits
                            hits[event] = step
                    assert hits == r["first_hits"]
                    if "place_stone" in hits:
                        assert hits["collect_stone"] < hits["place_stone"]
                    arm = r["arm"]
                    if phase == "acquisition":
                        check_counts(current[arm], r["graph_after"], hits, targets)
                        current[arm] = r["graph_after"]
                    else:
                        assert r["graph_after"] is None and r["commit"] is None
                        assert all(d["probe"] is None for d in r["decisions"])
                    graph = current[arm] if phase == "acquisition" else graphs[arm]
                    close(r["focal"], graph["alpha"][focal] / (graph["alpha"][focal] + graph["beta"][focal]))
                    prem = [d for d in r["decisions"] if d["target"] == "place_stone" and not d["mask"]["collect_stone"]]
                    rows[arm].append(dict(seed=r["seed"], placements=int("place_stone" in hits),
                        coverage=len(hits), actions=len(r["trace"]), premature_requests=len(prem),
                        successful_premature=sum(d["result"]["success"] for d in prem)))
                    total += 1
            expected = set(range(41321000 + 100 * stream, 41321064 + 100 * stream)) if phase == "acquisition" else set(range(41324000, 41324032))
            assert set(rows) == ({"N", "ES"} if phase == "acquisition" else {"raw", "one_edge", "N", "ES"})
            for arm, rs in rows.items():
                assert {r["seed"] for r in rs} == expected and len(rs) == len(expected)
                if phase == "acquisition":
                    assert current[arm] == graphs[arm]
                groups.append(dict(stream=stream, phase=phase, arm=arm, n=len(rs),
                    **{key: sum(r[key] for r in rs) for key in rs[0] if key != "seed"}))
    assert total == 512
    return dict(passed=True, rows=total, independent_alpha_beta_and_primitive_first_hits=True, groups=groups)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("native", "matched", "omission"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = {"native": native, "matched": matched, "omission": omission}[args.kind](args.folder)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("groups", "contrasts")}))


if __name__ == "__main__":
    main()
