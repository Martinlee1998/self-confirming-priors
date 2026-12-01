"""Classify retained native counterexamples by the actual elicited relation type."""
from collections import Counter, defaultdict
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXT = ROOT / "revision_neucom_20261118_extension"
INPUT = EXT / "experiments/deepseek_flash/analysis/proposals.json"
BANK = EXT / "experiments/native_determinism/recheck/formal"


def main():
    proposals = json.loads(INPUT.read_text(encoding="utf-8"))
    nodes = proposals["nodes"]
    valid = {s["id"]:s for s in proposals["slots"] if s["eligible"]}
    witnesses = defaultdict(list)
    own_counts = defaultdict(Counter)
    row_counts = Counter()
    seeds = set()
    for path in sorted(BANK.rglob("*.jsonl")):
        if not path.name.startswith(("acquisition", "evaluation")):
            continue
        slot = path.relative_to(BANK).parts[0]
        assert slot in valid
        for line, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not text.strip():
                continue
            row = json.loads(text)
            seeds.add(row["seed"])
            hit = {}
            for step in row["trace"]:
                for node in step["first_hits"]:
                    assert node not in hit
                    hit[node] = step["step"]
            assert all(bool(row["counts"][n]) == (n in hit) for n in nodes)
            row_counts[slot] += 1
            for a in nodes:
                for b in hit:
                    if a == b or (a in hit and hit[a] <= hit[b]):
                        continue
                    pair = (a,b)
                    own_counts[slot][pair] += 1
                    if len(witnesses[pair]) < 2:
                        witnesses[pair].append(dict(proposal=slot, file=path.relative_to(ROOT).as_posix(), line=line,
                            world=row["seed"], source_first_hit=hit.get(a), target_first_hit=hit[b],
                            source_final_count=row["counts"][a], target_final_count=row["counts"][b]))
    assert sum(row_counts.values()) == 2240, row_counts
    results = []
    for sid, slot in valid.items():
        edges = []
        for edge in slot["edges"]:
            pair = (edge["source"], edge["target"])
            if pair not in witnesses:
                continue
            edges.append(dict(edge, active=edge["prior_probability"] > .5,
                own_panel_counterexample_worlds=own_counts[sid][pair],
                native_counterexample_examples=witnesses[pair]))
        hard = [e for e in edges if e["edge_type"] == "hard_prerequisite"]
        results.append(dict(id=sid, evaluated_world_records=row_counts[sid],
            typed_hard_counterexamples=hard,
            active_hard_counterexamples=[e for e in hard if e["active"]],
            counterexamples_by_elicited_type=dict(Counter(e["edge_type"] for e in edges)),
            edges=edges))
    result = dict(eligible_proposals=len(valid), raw_world_records=sum(row_counts.values()),
        distinct_source_maps=len(seeds),
        source=INPUT.relative_to(ROOT).as_posix(), stable_bank=BANK.relative_to(ROOT).as_posix(),
        scope="Every eligible proposal, every stable individual-panel trajectory. Counts are repeated world executions, not independent maps. A target before/without source refutes a strict necessity reading; does not refute a helpfulness label.",
        proposals=results)
    (HERE/"hard_edge_witness_audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({s["id"]:{"hard":len(s["typed_hard_counterexamples"]),"active_hard":len(s["active_hard_counterexamples"]),
        "active_hard_with_own_witness":sum(e["own_panel_counterexample_worlds"] > 0 for e in s["active_hard_counterexamples"])} for s in results}))


if __name__ == "__main__":
    main()
