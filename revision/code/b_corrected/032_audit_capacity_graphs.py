"""Independent count and matched-budget accounting for the capacity graph panel."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import mean

from audit_native_increment import TARGETS, INDEX, N, close, edge

FOCAL = (("make_iron_sword", "eat_cow"), ("collect_stone", "place_stone"))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def expected_graph(mean_dir, pro2):
    inputs = {"mean": [read(mean_dir / f"repair_prior_{i}.json") for i in (1, 2, 3)],
              "pro2": [read(pro2)]}
    result = {}
    for prior, values in inputs.items():
        maps = [{(e["from_achievement"], e["to_achievement"]): e["prior_probability"]
                 for e in data["edge_priors"]} for data in values]
        p = [sum(m.get((a, b), .01) for m in maps) / len(maps) for a in TARGETS for b in TARGETS]
        result[prior] = [10 * q for q in p], [10 * (1 - q) for q in p]
    return result


def verify(r):
    h, n, ds = r["first_hit_steps"], r["native_steps"], r["decisions"]
    assert len(r["actions"]) == n <= 1024 and r["coverage"] == len(h)
    assert set(h) <= set(TARGETS) and all(1 <= t <= n for t in h.values())
    assert all(type(a) is int and 0 <= a < 17 for a in r["actions"])
    assert 0 < len(ds) <= 24
    last = 0
    for d in ds:
        assert d["start_step"] == last and 0 <= d["end_step"] - last <= 192
        assert d["mask"] == {t: h.get(t, n + 1) <= last for t in TARGETS}
        if r["actor"] != "script":
            assert d["end_step"] > last
        assert d["target_hit"] == (last < h.get(d["target"], n + 1) <= d["end_step"])
        last = d["end_step"]
    assert last == n
    before, after = r["graph_start"], r["graph_end"]
    if r["phase"] == "evaluation":
        assert before == after and not r["paired_commits"] and not r["ES_pair_credits"]
        assert all(d["probe"] is None for d in ds)
        return
    assert r["phase"] == "acquisition" and r["arm"] in ("N_paired", "ES_paired")
    alpha, beta = list(before["alpha"]), list(before["beta"])
    paired = Counter()
    for a, at in h.items():
        for b, bt in h.items():
            if at < bt:
                alpha[edge(a, b)] += 1
                beta[edge(b, a)] += 1
                paired[bt] += 2
    close(alpha, after["alpha"])
    close(beta, after["beta"])
    assert all(v == 0 for k in ("pending_positive", "pending_counter") for v in after[k])
    assert after["first_hit_count"] == before["first_hit_count"] + len(h)
    assert after["update_count"] == before["update_count"] + len(r["paired_commits"])
    last = 0
    for c in r["paired_commits"]:
        assert c["step"] >= last
        assert c["observations"] == sum(value for step, value in paired.items() if last < step <= c["step"])
        last = c["step"]
    assert last == n


def metrics(r, counts):
    counts.update(episodes=1, coverage=r["coverage"], actions=r["native_steps"], requests=len(r["decisions"]))
    h = r["first_hit_steps"]
    for name in h:
        counts["hit:" + name] += 1
    for a, b in FOCAL:
        stem = a + ">" + b
        counts[stem + ":forward"] += int(a in h and b in h and h[a] < h[b])
        counts[stem + ":reverse"] += int(a in h and b in h and h[b] < h[a])
        counts[stem + ":dependent_only"] += int(a not in h and b in h)
        counts[stem + ":dependent_requests"] += sum(d["target"] == b for d in r["decisions"])
        counts[stem + ":dependent_support"] += sum(b in d["ordinary_support"] for d in r["decisions"])


def audit(root, expected, require_all, continued):
    evidence, evaluation, samples, frozen, starts = defaultdict(Counter), defaultdict(Counter), {}, {}, {}
    common, totals = {}, Counter()
    actors = set()
    paths = sorted((root / "graph").glob("*/*/rows.jsonl.gz")) + sorted((root / "graph").glob("*/*/stream_*/rows.jsonl.gz"))
    for path in paths:
        if not (path.parent / "complete.json").exists():
            if require_all:
                raise AssertionError(f"Incomplete planned job: {path.parent}")
            continue
        start = read(path.parent / "start.json")
        finish = read(path.parent / "complete.json")
        actor, prior = start["actor"], start["prior"]
        if actor.startswith("continued_") and not continued:
            continue
        expected_stage = 0 if actor == "script" else 4000 if actor.startswith("legacy_") else 40000 if actor.startswith("continued_") else 20000
        assert start["stage"] == expected_stage
        assert tuple(start["target_order"]) == TARGETS and start["cuts"] == [16, 64]
        assert start["evals"] == list(range(42140000, 42140064)) and start["K0_shared_by_rules"]
        close(start["initial_graph"]["alpha"], expected[prior][0])
        close(start["initial_graph"]["beta"], expected[prior][1])
        actors.add(actor)
        starts[actor, prior] = start["initial_graph"]
        snapshots = {(s["stream"], s["arm"], s["cut"]): s["graph"]
                     for s in read(path.parent / "frozen_graphs.json")}
        assert len(snapshots) == 5 * len(start["streams"])
        prev = {(s, arm): start["initial_graph"] for s in start["streams"] for arm in ("N_paired", "ES_paired")}
        seen_acq, seen_eval, counts = set(), set(), Counter()
        for row in rows(path):
            verify(row)
            assert row["actor"] == actor and row["prior"] == prior and row["stream"] in start["streams"]
            stream, arm, seed = row["stream"], row["arm"], row["seed"]
            identity = row["reset_state_sha256"], row["decision_uniform_sha256"], row["primitive_uniform_sha256"]
            assert common.setdefault((stream, seed), identity) == identity
            counts.update({row["phase"]: 1, "actions": row["native_steps"]})
            if row["phase"] == "acquisition":
                assert row["cut"] is None and 1 <= row["ordinal"] <= 64
                assert seed == 42130000 + 1000 * stream + row["ordinal"] - 1
                key = stream, arm, row["ordinal"]
                assert key not in seen_acq and row["graph_start"] == prev[stream, arm]
                seen_acq.add(key)
                prev[stream, arm] = row["graph_end"]
                for cut in (16, 64):
                    if row["ordinal"] <= cut:
                        metrics(row, evidence[actor, prior, stream, arm, cut])
                if row["ordinal"] in (16, 64):
                    assert snapshots[stream, arm, row["ordinal"]] == row["graph_end"]
            else:
                cut = row["cut"]
                assert seed == 42140000 + row["ordinal"] - 1 and 1 <= row["ordinal"] <= 64
                assert (arm == "initial" and cut == 0) or (arm in ("N_paired", "ES_paired") and cut in (16, 64))
                assert row["graph_start"] == snapshots[stream, arm, cut]
                key = actor, prior, stream, arm, cut
                ix = key + (seed,)
                assert ix not in samples and ix not in seen_eval
                seen_eval.add(ix)
                samples[ix] = dict(coverage=row["coverage"], cow=int("eat_cow" in row["first_hit_steps"]),
                                   placement=int("place_stone" in row["first_hit_steps"]))
                frozen[key] = row["graph_start"]
                metrics(row, evaluation[key])
        for k in counts:
            assert counts[k] == finish[k]
        assert len(seen_acq) == 128 * len(start["streams"])
        assert len(seen_eval) == 320 * len(start["streams"])
        totals.update(counts)
    assert totals["acquisition"] > 0 and totals["evaluation"] > 0
    expected_actors = {"legacy_41101001", "legacy_41101002", "script"}
    expected_actors.update(f"enriched_{i}" for i in range(42110001, 42110005))
    expected_actors.update(f"{kind}_{i}" for kind in ("archived", "enriched512") for i in (42110001, 42110002))
    if continued:
        expected_actors.update(f"continued_{i}" for i in range(42110001, 42110005))
    if require_all:
        assert actors == expected_actors
        assert totals["acquisition"] + totals["evaluation"] == (39424 if continued else 32256)
        expected_cells = set()
        for actor in expected_actors:
            priors = ("pro2", "mean") if actor == "script" or actor.startswith(("legacy_", "enriched_")) else ("pro2",)
            for prior in priors:
                for stream in range(4):
                    expected_cells.add((actor, prior, stream, "initial", 0))
                    for arm in ("N_paired", "ES_paired"):
                        for cut in (16, 64):
                            expected_cells.add((actor, prior, stream, arm, cut))
        assert set(evaluation) == expected_cells
    contrast = []
    for key, counts in sorted(evaluation.items()):
        actor, prior, stream, arm, cut = key
        assert counts["episodes"] == 64
        if arm == "initial":
            continue
        controls = [("initial", 0), ("N_paired", cut)]
        for control_arm, control_cut in controls:
            changes = []
            for seed in range(42140000, 42140064):
                current = samples[key + (seed,)]
                reference = samples[(actor, prior, stream, control_arm, control_cut, seed)]
                changes.append({m: current[m] - reference[m] for m in current})
            graph = frozen[key]
            focal = {}
            for a, b in FOCAL:
                idx = edge(a, b)
                probability = graph["alpha"][idx] / (graph["alpha"][idx] + graph["beta"][idx])
                focal[a + ">" + b] = dict(probability=probability, active=probability > .5,
                                          alpha=graph["alpha"][idx], beta=graph["beta"][idx])
            contrast.append(dict(key=key, control=(control_arm, control_cut), n=64, focal=focal,
                                 delta={m: mean(r[m] for r in changes) for m in changes[0]}))
    return dict(verified=True, actors=sorted(actors), physical=totals["acquisition"] + totals["evaluation"],
                totals=dict(totals), contrasts=contrast,
                acquisition=[dict(key=k, **v) for k, v in sorted(evidence.items())],
                evaluation=[dict(key=k, **v) for k, v in sorted(evaluation.items())])


def main():
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--mean-dir", type=Path, required=True)
    p.add_argument("--pro2", type=Path, required=True)
    p.add_argument("--require-all", action="store_true")
    p.add_argument("--continued", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = audit(a.root, expected_graph(a.mean_dir, a.pro2), a.require_all, a.continued)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({k: result[k] for k in ("verified", "actors", "physical", "totals")}))


if __name__ == "__main__":
    main()
