"""Describe the complete fixed timing cohort; no model or simulator execution."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("raw", type=Path)
p.add_argument("audit", type=Path)
p.add_argument("output", type=Path)
a = p.parse_args()
v = json.loads(a.audit.read_text())
assert v["verified"] and v["panel"] == "timing" and v["physical"] == 11264
enrollment = {
    "primary_actors": ["legacy_41101001", "legacy_41101002",
                       *[f"enriched_{seed}" for seed in range(42110001, 42110005)], "script"],
    "secondary_corpus_controls": [f"{corpus}_{seed}" for corpus in ("archived", "enriched512")
                                   for seed in (42110001, 42110002)],
}
assert set().union(*map(set, enrollment.values())) == {r["actor"] for r in v["summaries"]}


def signs_of(cells):
    counts = Counter("positive" if r["delta_hit_rate_now_minus_defer"] > 0 else
                     "negative" if r["delta_hit_rate_now_minus_defer"] < 0 else "equal" for r in cells)
    return {key: counts[key] for key in ("positive", "equal", "negative")}


successes = violations = physical = 0
for f in sorted((a.raw / "timing").glob("*/*/rows.jsonl.gz")):
    assert f.with_name("complete.json").is_file()
    with gzip.open(f, "rt") as h:
        for line in h:
            r = json.loads(line)
            physical += 1
            hits = r["first_hits"]
            if r["target"] in hits:
                successes += 1
                violations += int(r["source"] not in hits or hits[r["source"]] >= hits[r["target"]])
assert physical == v["physical"]
groups = []
for horizon in (192, 1024):
    cells = [r for r in v["summaries"] if r["horizon"] == horizon]
    assert len(cells) == 44
    groups.append(dict(horizon=horizon, actor_pair_cells=44, signed_now_minus_defer=signs_of(cells)))
    if horizon == 1024:
        total = sum(2 * r["paired_counts"].get("both", 0) +
                    r["paired_counts"].get("now_only", 0) +
                    r["paired_counts"].get("defer_only", 0) for r in cells)
        assert total == successes
placement = []
for r in v["summaries"]:
    if r["horizon"] != 1024 or r["target"] != "place_stone" or not r["actor"].startswith("enriched_"):
        continue
    c = r["paired_counts"]
    placement.append(dict(actor=r["actor"], n=r["n"], now=c.get("both", 0)+c.get("now_only", 0),
                          defer=c.get("both", 0)+c.get("defer_only", 0),
                          now_only=c.get("now_only", 0), defer_only=c.get("defer_only", 0)))
assert len(placement) == 4
strata = []
for group, actors in enrollment.items():
    endpoints = []
    for horizon in (192, 1024):
        cells = [r for r in v["summaries"] if r["horizon"] == horizon and r["actor"] in actors]
        assert len(cells) == len(actors) * 4
        per_pair = []
        for source, target in sorted({(r["source"], r["target"]) for r in cells}):
            pair_cells = [r for r in cells if (r["source"], r["target"]) == (source, target)]
            assert len(pair_cells) == len(actors)
            per_pair.append(dict(source=source, target=target, actor_cells=len(pair_cells),
                                 signed_now_minus_defer=signs_of(pair_cells)))
        endpoints.append(dict(horizon=horizon, actor_pair_cells=len(cells),
                              signed_now_minus_defer=signs_of(cells), per_pair=per_pair))
    strata.append(dict(enrollment=group, actors=actors, physical=len(actors) * 4 * 128 * 2,
                       horizon_summaries=endpoints))
assert sum(s["physical"] for s in strata) == physical
out = dict(verified=True, physical=physical, target_successes=successes,
           successful_trials_without_strict_source_before_target=violations,
           horizon_summaries=groups, full_corpus_placement=placement, enrollment_strata=strata,
           sign_summary_scope="Descriptive actor-pair counts, not independent fits; primary actors and secondary controls were enrolled separately.")
with a.output.open("x", encoding="utf8") as h:
    json.dump(out, h, indent=2, allow_nan=False)
print(json.dumps(out))
