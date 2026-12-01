"""Descriptive E-only raw contrasts; no policy calls or additional trials."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from audit_native_increment import TARGETS, edge, records, read


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("formal", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    complete = read(args.formal / "complete.json")
    assert complete["acquisition"] == 4608 and complete["evaluation"] == 11520
    aggregates = defaultdict(Counter)
    focal, counterpart = {}, {}
    differences = []
    equal = Counter()
    for fit in (41101001, 41101002):
        root = args.formal / str(fit)
        for path in [*sorted(root.glob("acq_*.jsonl.gz")), *sorted(root.glob("eval_*.jsonl.gz"))]:
            for r in records(path):
                mode, arm, phase = r["initialization"], r["arm"], r["phase"]
                key = phase, mode, arm
                hit = r["first_hit_steps"]
                aggregates[key].update(episodes=1, actions=r["native_steps"], coverage=len(hit),
                                       cow=int("eat_cow" in hit),
                                       probe_windows=sum(d["probe"] is not None for d in r["decisions"]),
                                       numeric_soft_reactivations=len(r["newly_numeric_active_soft"]))
                if (mode, arm) in (("projected", "type_witness"), ("persistent_soft", "N_witness")):
                    paired_key = fit, r["proposal"], r["stream"], phase, r["seed"]
                    value = (r["actions"], [(d["target"], d["start_step"], d["end_step"]) for d in r["decisions"]],
                             hit, r["graph_start"], r["graph_end"])
                    if paired_key in counterpart:
                        other = counterpart.pop(paired_key)
                        assert other[0] != (mode, arm)
                        equal[phase + ":pairs"] += 1
                        equal[phase + ":all_fields_equal"] += value == other[1]
                        for index, field in enumerate(("actions", "requests", "first_hits", "graph_start", "graph_end")):
                            equal[phase + ":" + field + "_equal"] += value[index] == other[1][index]
                        equal[phase + ":coverage_equal"] += len(hit) == len(other[1][2])
                        equal[phase + ":cow_hit_equal"] += ("eat_cow" in hit) == ("eat_cow" in other[1][2])
                        if value != other[1]:
                            differences.append(dict(pair=list(paired_key),
                                                    current_mode=mode, other_mode=other[0][0],
                                                    current_coverage=len(hit), other_coverage=len(other[1][2]),
                                                    current_cow="eat_cow" in hit, other_cow="eat_cow" in other[1][2]))
                    else:
                        counterpart[paired_key] = ((mode, arm), value)
                if phase == "acquisition" and r["proposal"] == "pro_3":
                    fkey = fit, mode, arm
                    if fkey not in focal:
                        focal[fkey] = dict(initial_alpha=r["graph_start"]["alpha"][edge("collect_stone", "place_stone")],
                                          initial_beta=r["graph_start"]["beta"][edge("collect_stone", "place_stone")],
                                          worlds=0, strict_stone_before_placement=0, placement_only=0)
                    f = focal[fkey]
                    f["worlds"] += 1
                    f["strict_stone_before_placement"] += ("collect_stone" in hit and "place_stone" in hit
                                                           and hit["collect_stone"] < hit["place_stone"])
                    f["placement_only"] += "place_stone" in hit and "collect_stone" not in hit
                    f["final_alpha"] = r["graph_end"]["alpha"][edge("collect_stone", "place_stone")]
                    f["final_beta"] = r["graph_end"]["beta"][edge("collect_stone", "place_stone")]
    assert not counterpart
    for value in focal.values():
        assert value["worlds"] == 64 and value["placement_only"] == 0
        assert abs(value["final_alpha"] - value["initial_alpha"] - value["strict_stone_before_placement"]) < 1e-10
        value["final_score"] = value["final_alpha"] / (value["final_alpha"] + value["final_beta"])
        value["active"] = value["final_score"] > .5
    output = dict(cohort="E (new 12-slot request cohort, nine eligible replies)",
                  descriptive_only=True, witness_arm_equality=dict(equal),
                  witness_arm_nonidentical_pairs=differences,
                  arms=[dict(phase=k[0], mode=k[1], arm=k[2], **v) for k, v in aggregates.items()],
                  E_Pro3_omitted_stone_placement=[dict(fit=k[0], mode=k[1], arm=k[2], **v) for k, v in focal.items()])
    with args.out.open("x", encoding="utf8") as handle:
        json.dump(output, handle, indent=2)
    print(json.dumps({"witness_arm_equality": output["witness_arm_equality"],
                      "E_Pro3_omitted_stone_placement": output["E_Pro3_omitted_stone_placement"]}))


if __name__ == "__main__":
    main()
