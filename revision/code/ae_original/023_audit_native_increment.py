"""Independent raw-record accounting for the locked A/E native comparisons."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import mean

TARGETS = tuple("collect_coal collect_diamond collect_drink collect_iron collect_sapling collect_stone collect_wood defeat_skeleton defeat_zombie eat_cow eat_plant make_iron_pickaxe make_iron_sword make_stone_pickaxe make_stone_sword make_wood_pickaxe make_wood_sword place_furnace place_plant place_stone place_table wake_up".split())
INDEX = {name: i for i, name in enumerate(TARGETS)}
N = len(TARGETS)
COW, SWORD = "eat_cow", "make_iron_sword"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def records(path):
    with gzip.open(path, "rt", encoding="utf8") as handle:
        for line in handle:
            yield json.loads(line)


def close(a, b):
    assert len(a) == len(b)
    assert all(math.isclose(x, y, rel_tol=0, abs_tol=1e-10) for x, y in zip(a, b))


def edge(a, b):
    return INDEX[a] * N + INDEX[b]


def verify(row):
    hits, ds, n = row["first_hit_steps"], row["decisions"], row["native_steps"]
    assert row["coverage"] == len(hits) and set(hits) <= set(TARGETS)
    assert len(row["actions"]) == n and 0 < n <= 1024 and 0 < len(ds) <= 24
    assert all(type(a) is int and 0 <= a < 17 for a in row["actions"])
    assert all(type(step) is int and 1 <= step <= n for step in hits.values())
    previous = 0
    for d in ds:
        assert d["start_step"] == previous and 0 < d["end_step"] - previous <= 192
        assert d["mask"] == {t: hits.get(t, n + 1) <= previous for t in TARGETS}
        assert d["target_hit"] == (hits.get(d["target"]) == d["end_step"])
        previous = d["end_step"]
    assert previous == n
    start, end = row["graph_start"], row["graph_end"]
    if row["phase"] == "frozen":
        assert start == end
        assert not row["paired_commits"] and not row["witnesses"] and not row["ES_pair_credits"]
        assert all(d["probe"] is None for d in ds)
        return
    assert row["phase"] == "acquisition"
    alpha, beta = list(start["alpha"]), list(start["beta"])
    assert len(alpha) == len(beta) == N * N
    observations = Counter()
    for a, at in hits.items():
        for b, bt in hits.items():
            if at < bt:
                alpha[edge(a, b)] += 1
                beta[edge(b, a)] += 1
                observations[bt] += 2
    commits = row["paired_commits"]
    assert commits and commits[-1]["step"] == n and commits[-1]["trigger"] == "terminal"
    last = 0
    for c in commits:
        assert c["step"] >= last
        assert c["observations"] == sum(v for step, v in observations.items() if last < step <= c["step"])
        last = c["step"]
    expected_witnesses = set()
    for a in TARGETS:
        for b in hits:
            ix = edge(a, b)
            if a not in hits and start["alpha"][ix] / (start["alpha"][ix] + start["beta"][ix]) > .5:
                expected_witnesses.add((a, b))
    assert len(row["witnesses"]) == len(expected_witnesses)
    assert {tuple(w["edge"]) for w in row["witnesses"]} == expected_witnesses
    for witness in row["witnesses"]:
        a, b = witness["edge"]
        ix = edge(a, b)
        assert witness["target_first_step"] == hits[b]
        assert witness["beta_added"] == int(row["arm"].endswith("_witness"))
        assert math.isclose(witness["p_after_paired"], alpha[ix] / (alpha[ix] + beta[ix]), abs_tol=1e-12)
        beta[ix] += witness["beta_added"]
        assert math.isclose(witness["p_final"], alpha[ix] / (alpha[ix] + beta[ix]), abs_tol=1e-12)
    close(alpha, end["alpha"])
    close(beta, end["beta"])
    assert all(v == 0 for name in ("pending_positive", "pending_counter") for v in end[name])
    assert end["first_hit_count"] == start["first_hit_count"] + len(hits)
    assert end["update_count"] == start["update_count"] + len(commits)
    if row["initialization"] == "persistent_soft":
        assert not row["enabled_soft_end"] and all(d["probe"] is None for d in ds)


def initial(prior, mode):
    supplied = {(x["from_achievement"], x["to_achievement"]): x for x in prior["edge_priors"]}
    out = []
    for a in TARGETS:
        for b in TARGETS:
            item = supplied.get((a, b))
            p = .01 if item is None else item["prior_probability"]
            if mode != "raw" and item and item["edge_type"] == "soft_facilitator":
                p = .01
            out.append(p)
    return [10 * p for p in out], [10 * (1 - p) for p in out]


def group_key(row):
    return (row["fit"], row["proposal"], row["stream"], row["initialization"], row["arm"], row["snapshot_depth"])


def measure(row, sums):
    h = row["first_hit_steps"]
    sums.update(n=1, coverage=len(h), cow=int(COW in h), sword=int(SWORD in h),
                actions=row["native_steps"], requests=len(row["decisions"]),
                cow_requests=sum(d["target"] == COW for d in row["decisions"]),
                cow_without_sword=int(COW in h and SWORD not in h),
                sword_before_cow=int(SWORD in h and COW in h and h[SWORD] < h[COW]),
                cow_before_sword=int(SWORD in h and COW in h and h[COW] < h[SWORD]),
                witnessed=sum(w["beta_added"] for w in row["witnesses"]),
                reopened_soft=len(row["newly_numeric_active_soft"]),
                credited_challenges=sum(c["discriminating"] for c in row["ES_pair_credits"]))
    for t in h:
        sums["hit:" + t] += 1


def audit(folder, locked, proposals):
    complete = read(folder / "complete.json")
    groups, worlds = defaultdict(Counter), defaultdict(dict)
    previous, snapshots, reset = {}, {}, {}
    counts = Counter()
    slots = locked["fixed_proposal_slots"]
    configs = [(s, st, init, arm) for s in slots for st in locked["streams"]
               for init, arms in locked["arms"].items() for arm in arms]
    adaptive = [c for c in configs if c[3] != "fixed"]
    priors = {s: read(proposals / f"{s}.json") for s in slots}
    expected_initial = {(s, init): initial(priors[s], init) for s in slots for init in locked["arms"]}
    acq_metrics = defaultdict(Counter)

    def shared(row):
        key = row["stream"], row["seed"]
        identity = tuple(row[k] for k in ("reset_rgb_sha256", "reset_state_sha256",
                                         "primitive_uniform_sha256", "decision_uniform_sha256"))
        assert reset.setdefault(key, identity) == identity

    for fit in locked["fits"]:
        root = folder / str(fit)
        per_fit = Counter()
        for depth in range(1, locked["acquisition_worlds"] + 1):
            path = root / f"acq_{depth:03d}.jsonl.gz"
            rows = list(records(path))
            assert len(rows) == len(adaptive)
            for row, (slot, stream, mode, arm) in zip(rows, adaptive):
                assert (row["fit"], row["proposal"], row["stream"], row["initialization"], row["arm"], row["ordinal"], row["seed"]) == (
                    fit, slot, stream["id"], mode, arm, depth, stream["acquisition_first"] + depth - 1)
                assert row["snapshot_depth"] is None
                verify(row)
                shared(row)
                key = (fit, slot, stream["id"], mode, arm)
                if depth == 1:
                    a, b = expected_initial[slot, mode]
                    close(a, row["graph_start"]["alpha"])
                    close(b, row["graph_start"]["beta"])
                else:
                    assert previous[key] == row["graph_start"]
                previous[key] = row["graph_end"]
                measure(row, acq_metrics[key])
                per_fit.update(acquisition=1, actions=row["native_steps"])
                if depth in locked["snapshots"]:
                    snapshots[key + (depth,)] = row["graph_end"]
            assert read(path.with_suffix(".cost.json"))["actions"] == sum(r["native_steps"] for r in rows)
        for path in sorted(root.glob("eval_*.jsonl.gz")):
            batch_actions = 0
            for row in records(path):
                verify(row)
                shared(row)
                assert row["phase"] == "frozen" and row["fit"] == fit
                st = next(s for s in locked["streams"] if s["id"] == row["stream"])
                assert row["seed"] == st["evaluation_first"] + row["ordinal"] - 1
                assert 1 <= row["ordinal"] <= locked["evaluation_worlds"]
                key = group_key(row)
                if row["arm"] == "fixed":
                    assert row["snapshot_depth"] == 0
                    a, b = expected_initial[row["proposal"], row["initialization"]]
                    close(a, row["graph_start"]["alpha"])
                    close(b, row["graph_start"]["beta"])
                else:
                    assert row["graph_start"] == snapshots[key]
                assert row["seed"] not in worlds[key]
                worlds[key][row["seed"]] = (row["coverage"], int(COW in row["first_hit_steps"]))
                measure(row, groups[key])
                batch_actions += row["native_steps"]
                per_fit.update(evaluation=1, actions=row["native_steps"])
            assert read(path.with_suffix(".cost.json"))["actions"] == batch_actions
        assert dict(per_fit) == read(root / "complete.json")
        counts.update(per_fit)
    assert all(counts[k] == complete[k] for k in counts)
    assert counts["acquisition"] + counts["evaluation"] == locked["physical_episodes"]["total"]
    assert counts["acquisition"] == locked["physical_episodes"]["acquisition"]
    assert counts["evaluation"] == locked["physical_episodes"]["evaluation"]
    assert len(reset) == complete["matched_world_keys"]
    expected = set()
    for fit in locked["fits"]:
        for slot, stream, mode, arm in configs:
            for depth in ([0] if arm == "fixed" else locked["snapshots"]):
                expected.add((fit, slot, stream["id"], mode, arm, depth))
    assert set(groups) == set(worlds) == expected
    assert all(g["n"] == locked["evaluation_worlds"] for g in groups.values())
    contrasts = []
    for key, observations in worlds.items():
        fit, slot, stream, mode, arm, depth = key
        if arm == "fixed":
            continue
        controls = [("projected_fixed", (fit, slot, stream, "projected", "fixed", 0)),
                    ("projected_N_same_budget", (fit, slot, stream, "projected", "N_paired", depth))]
        if mode == "raw":
            controls.append(("raw_fixed", (fit, slot, stream, "raw", "fixed", 0)))
        for name, control_key in controls:
            assert set(observations) == set(worlds[control_key])
            differences = [(observations[s][0] - worlds[control_key][s][0],
                            observations[s][1] - worlds[control_key][s][1]) for s in sorted(observations)]
            contrasts.append(dict(key=list(key), control=name, n=len(differences),
                                  delta_coverage=mean(d[0] for d in differences),
                                  delta_cow_rate=mean(d[1] for d in differences)))
    aggregate = defaultdict(list)
    for c in contrasts:
        fit, slot, stream, mode, arm, depth = c["key"]
        aggregate[(mode, arm, depth, c["control"])].append(c)
    summaries = []
    for key, cells in aggregate.items():
        by_proposal, by_fit, by_model = defaultdict(list), defaultdict(list), defaultdict(list)
        for cell in cells:
            by_fit[str(cell["key"][0])].append(cell["delta_coverage"])
            by_proposal[cell["key"][1]].append(cell["delta_coverage"])
            by_model["Pro" if cell["key"][1].startswith("pro_") else "Flash"].append(cell)
        values = [c["delta_coverage"] for c in cells]
        summaries.append(dict(key=list(key), cells=len(cells), delta_coverage=mean(values),
                              delta_cow_rate=mean(c["delta_cow_rate"] for c in cells),
                              coverage_positive=sum(v > 0 for v in values),
                              coverage_zero=sum(v == 0 for v in values),
                              coverage_negative=sum(v < 0 for v in values),
                              by_fit={k: mean(v) for k, v in by_fit.items()},
                              by_proposal={k: mean(v) for k, v in by_proposal.items()},
                              by_model={k: dict(cells=len(v), proposals=len({c["key"][1] for c in v}),
                                                delta_coverage=mean(c["delta_coverage"] for c in v),
                                                delta_cow_rate=mean(c["delta_cow_rate"] for c in v),
                                                coverage_positive=sum(c["delta_coverage"] > 0 for c in v),
                                                coverage_zero=sum(c["delta_coverage"] == 0 for c in v),
                                                coverage_negative=sum(c["delta_coverage"] < 0 for c in v))
                                        for k, v in by_model.items()}))
    primary = next(s for s in summaries if s["key"] == ["projected", "ES_paired", 64, "projected_fixed"])
    return dict(verified=True, counts=dict(counts), matched_world_keys=len(reset), primary=primary,
                denominators=dict(fits=len(locked["fits"]), proposals=len(slots), streams=len(locked["streams"]),
                                  frozen_worlds_per_graph=locked["evaluation_worlds"]),
                evaluation=[dict(key=list(k), **v) for k, v in sorted(groups.items())],
                acquisition=[dict(key=list(k), **v) for k, v in sorted(acq_metrics.items())],
                contrasts=contrasts, summaries=summaries)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--formal", type=Path)
    p.add_argument("--lock", type=Path)
    p.add_argument("--proposals", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--test-batch", type=Path)
    args = p.parse_args()
    if args.test_batch:
        rows = list(records(args.test_batch))
        for row in rows:
            verify(row)
        import copy
        changed = copy.deepcopy(rows[0])
        changed["coverage"] += 1
        try:
            verify(changed)
        except AssertionError:
            pass
        else:
            raise AssertionError("Failed to reject incorrect coverage")
        changed = copy.deepcopy(rows[0])
        changed["graph_end"]["alpha"][0] += 1
        try:
            verify(changed)
        except AssertionError:
            pass
        else:
            raise AssertionError("Failed to reject incorrect posterior")
        print(json.dumps(dict(test_passed=True, checked_rows=len(rows), corruption_cases_rejected=2)))
        return
    result = audit(args.formal, read(args.lock), args.proposals)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps(dict(verified=result["verified"], counts=result["counts"], primary=result["primary"])))


if __name__ == "__main__":
    main()
