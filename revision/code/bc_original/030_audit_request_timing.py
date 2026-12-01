"""Independent matched-pair reductions of request-timing and direct-goal records."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

PAIRS = (("collect_wood", "place_table"), ("place_table", "make_wood_pickaxe"),
         ("make_wood_pickaxe", "collect_stone"), ("collect_stone", "place_stone"))
FOCUS = ("collect_wood", "place_table", "make_wood_pickaxe", "collect_stone", "place_stone",
         "make_wood_sword", "make_iron_sword", "eat_cow")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def verify(r):
    n = len(r["actions"])
    h, target, source = r["first_hits"], r["target"], r["source"]
    assert 0 <= n <= 1024 and all(type(a) is int and 0 <= a < 17 for a in r["actions"])
    assert all(type(t) is int and 1 <= t <= n for t in h.values())
    assert r["target_hit_192"] == (h.get(target, 1025) <= 192)
    assert r["target_hit_1024"] == (target in h)
    assert r["stop"] in ("target_hit", "native_terminal", "action_cap", "script_no_progress")
    assert (r["stop"] == "target_hit") == (target in h)
    if target in h:
        assert h[target] == n
    if r["stop"] == "action_cap":
        assert n == 1024
    if r["stop"] == "script_no_progress":
        assert r["actor"] == "script"
    prior = None if source is None or target not in h else source in h and h[source] < h[target]
    assert r["source_before_target_when_target_hit"] == prior
    switch = r["switch_after_step"]
    if switch is not None:
        assert r["arm"] == "defer" and h.get(source) == switch and 1 <= switch <= n
        if switch == n:
            assert r["stop"] == "script_no_progress"
    if r["arm"] in ("now", "direct"):
        assert switch is None


def audit(root, panel, require_all, continued=False):
    data = {}
    matched_reset = {}
    physical = actions = 0
    complete_paths, pending = [], []
    for actor_dir in sorted((root / panel).glob("*")):
        if not actor_dir.is_dir():
            continue
        completed = [p for p in actor_dir.glob("*/rows.jsonl.gz") if (p.parent / "complete.json").is_file()]
        if not completed:
            pending.append(actor_dir.name)
            continue
        receipts = [read(p.parent / "complete.json") for p in completed]
        parts = {r["parts"] for r in receipts}
        assert len(parts) == 1
        expected_parts = next(iter(parts))
        assert len({(r["actor"], r["stage"]) for r in receipts}) == 1
        if len(receipts) != expected_parts or {r["part"] for r in receipts} != set(range(expected_parts)):
            pending.append(actor_dir.name)
            continue
        complete_paths.extend(sorted(completed))
    for path in complete_paths:
        done = read(path.parent / "complete.json")
        assert done["panel"] == panel
        counts = Counter()
        count = cost = 0
        for r in rows(path):
            verify(r)
            assert r["actor"] == done["actor"] and r["stage"] == done["stage"]
            if panel == "timing":
                assert (r["source"], r["target"]) in PAIRS and r["arm"] in ("now", "defer")
                assert 42210000 <= r["seed"] < 42210128
                base = 42210000
            else:
                assert r["source"] is None and r["target"] in FOCUS and r["arm"] == "direct"
                assert 42120000 <= r["seed"] < 42120064
                base = 42120000
            assert (r["seed"] - base) % done["parts"] == done["part"]
            key = (r["actor"], r["stage"], r["source"], r["target"], r["seed"], r["arm"])
            assert key not in data
            data[key] = r
            identity = (r["reset_sha256"], r["action_uniform_sha256"])
            assert matched_reset.setdefault(r["seed"], identity) == identity
            count += 1
            cost += len(r["actions"])
            counts[r["stop"]] += 1
        assert count == done["rows"] and cost == done["actions"] and dict(counts) == done["stops"]
        physical += count
        actions += cost
    assert data
    actors = sorted({key[:2] for key in data})
    if panel == "timing" and require_all:
        assert not continued
        expected = {("legacy_41101001", 4000), ("legacy_41101002", 4000), ("script", 0)}
        expected.update((f"enriched_{seed}", 20000) for seed in range(42110001, 42110005))
        expected.update((f"{kind}_{seed}", 20000) for kind in ("archived", "enriched512")
                        for seed in (42110001, 42110002))
        assert set(actors) == expected and physical == 11264
    if panel == "dev" and require_all:
        expected = {("legacy_41101001", 4000), ("legacy_41101002", 4000), ("script", 0)}
        expected.update((f"enriched_{seed}", stage) for seed in range(42110001, 42110005)
                        for stage in (4000, 12000, 20000))
        expected.update((f"{kind}_{seed}", stage) for kind in ("archived", "enriched512")
                        for seed in (42110001, 42110002) for stage in (4000, 12000, 20000))
        if continued:
            expected.update((f"continued_{seed}", 40000) for seed in range(42110001, 42110005))
        assert set(actors) == expected and physical == (15872 if continued else 13824)
    summaries = []
    for actor, stage in actors:
        if panel == "dev":
            for target in FOCUS:
                rr = [data[(actor, stage, None, target, seed, "direct")] for seed in range(42120000, 42120064)]
                summaries.append(dict(actor=actor, stage=stage, target=target, n=64,
                                      hit_192=sum(r["target_hit_192"] for r in rr),
                                      hit_1024=sum(r["target_hit_1024"] for r in rr),
                                      actions=sum(len(r["actions"]) for r in rr)))
            continue
        for source, target in PAIRS:
            for horizon in (192, 1024):
                counts = Counter()
                delta_time = []
                costs = Counter()
                for seed in range(42210000, 42210128):
                    now = data[(actor, stage, source, target, seed, "now")]
                    defer = data[(actor, stage, source, target, seed, "defer")]
                    a = now["first_hits"].get(target, 1025) <= horizon
                    b = defer["first_hits"].get(target, 1025) <= horizon
                    counts[("both" if b else "now_only") if a else ("defer_only" if b else "neither")] += 1
                    for label, row in (("now", now), ("defer", defer)):
                        costs[label] += min(len(row["actions"]), horizon)
                    ta = min(now["first_hits"].get(target, 1025), horizon + 1)
                    tb = min(defer["first_hits"].get(target, 1025), horizon + 1)
                    delta_time.append(ta - tb)
                    if a and source in now["first_hits"] and now["first_hits"][source] < now["first_hits"][target]:
                        counts["now_success_with_incidental_source"] += 1
                assert sum(counts[k] for k in ("both", "now_only", "defer_only", "neither")) == 128
                summaries.append(dict(actor=actor, stage=stage, source=source, target=target, horizon=horizon,
                                      n=128, paired_counts=dict(counts), actual_actions=dict(costs),
                                      delta_hit_rate_now_minus_defer=(counts["now_only"] - counts["defer_only"]) / 128,
                                      restricted_time_now_minus_defer=mean(delta_time)))
    return dict(verified=True, panel=panel, physical=physical, actions=actions, actors=actors,
                incomplete_actor_panels_omitted=pending, summaries=summaries)


def main():
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--panel", choices=("timing", "dev"), default="timing")
    p.add_argument("--require-all", action="store_true")
    p.add_argument("--continued", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = audit(args.root, args.panel, args.require_all, args.continued)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({k: result[k] for k in ("verified", "panel", "physical", "actions", "actors")}))


if __name__ == "__main__":
    main()
