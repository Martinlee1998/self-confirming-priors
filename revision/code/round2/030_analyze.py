"""Offline, deterministic adjudication of the nine preregistered language prior slots.

Run with python -B analyze.py. No capture, Crafter, learner, or credential inputs.
"""
from __future__ import annotations

import collections
import hashlib
import itertools
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
METHOD = ROOT / "experiments/alpagd_rl"
SCRIPTS = METHOD / "scripts"
sys.path.insert(0, str(SCRIPTS))
from parse_validate_graph_prior_output_v1 import validate_prior
# Only pure text extraction and forbidden-pattern scan are called; no provider routines.
from run_g6_llm_prior_capture_pilot_v1 import extract_json_text, leakage_hits

HIST = ROOT / "results/alpagd_g7_prompt_schema_repair_capture_v1"
NODEFILE = METHOD / "reference/alpagd_reference_graph_crafter_v1.json"
SCHEMAFILE = METHOD / "schemas/alpagd_graph_prior_schema_v1.json"
SOURCEFILE = METHOD / "sources/crafter_achievements_v1.json"
COHORTS = ("historical_pro", "fresh_pro", "flash")
MODELS = dict(historical_pro="deepseek-v4-pro", fresh_pro="deepseek-v4-pro", flash="deepseek-flash")
COW = ("make_iron_sword", "eat_cow")
CHAIN = ("place_table", "make_wood_pickaxe", "collect_stone", "make_stone_pickaxe", "collect_iron")
FLOOR = .01


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def desc(path):
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": digest_bytes(path.read_bytes())}


def output(path, data):
    tmp = path.with_suffix(".writing")
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)


def extra_keys(obj, schema):
    """The deployed G7 validator doesn't check additionalProperties: report separately."""
    checks = [("prior", obj, schema["properties"])]
    for name, token in (("node_priors", "node_prior"), ("edge_priors", "edge_prior")):
        if isinstance(obj.get(name), list):
            checks.extend((f"{name}[{i}]", v, schema["$defs"][token]["properties"])
                          for i, v in enumerate(obj[name]) if isinstance(v, dict))
    return [f"{name}: {key}" for name, item, allowed in checks for key in item if key not in allowed]


def inspect_content(content, model, expected, schema, source):
    """Strict prompt diagnostics do not silently redefine historical G7 schema validity."""
    detail = {"parse_ok": False, "g7_schema_valid": None, "json_only": False,
              "fixed_model_match": None, "embedded_hash_match": None, "strict_prompt_contract": False,
              "json_duplicate_object_keys": [], "g7_errors": [], "extra_keys": [],
              "content_sha256": None, "output_leakage_pattern_count": None}
    if not isinstance(content, str) or not content.strip():
        detail["g7_errors"] = ["missing or empty content"]
        return None, detail
    detail["output_leakage_pattern_count"] = len(leakage_hits(content))
    detail["content_sha256"] = digest_bytes(content.encode())
    def object_pairs(pairs):
        seen = {}
        for k, v in pairs:
            if k in seen:
                detail["json_duplicate_object_keys"].append(k)
            seen[k] = v
        return seen
    try:
        value = json.loads(extract_json_text(content), object_pairs_hook=object_pairs)
        detail["parse_ok"] = True
    except (ValueError, RecursionError) as err:
        detail["g7_errors"] = [type(err).__name__ + ": " + str(err)]
        return None, detail
    try:
        detail["json_only"] = isinstance(json.loads(content), dict)
    except (ValueError, RecursionError):
        pass
    if not isinstance(value, dict):
        detail.update(g7_schema_valid=False, g7_errors=["top-level prior must be object"])
        return None, detail
    try:
        errors = validate_prior(value, schema, source)
    except (TypeError, ValueError, OverflowError, RecursionError) as err:
        # The historical CLI exits nonzero for malformed/unhashable achievement/type fields.
        errors = [f"historical validator raised {type(err).__name__}: {err}"]
    detail.update(g7_errors=errors, g7_schema_valid=not errors, extra_keys=extra_keys(value, schema),
                  fixed_model_match=value.get("provider_model") == model,
                  embedded_hash_match=value.get("prompt_hash") == expected)
    detail["strict_prompt_contract"] = bool(not errors and detail["json_only"] and detail["fixed_model_match"]
        and detail["embedded_hash_match"] and not detail["extra_keys"] and not detail["json_duplicate_object_keys"])
    return value, detail


def inspect_slot(group, i, plan, archives, nodes, schema, source):
    model = MODELS[group]
    key = str(i) if group == "flash" else f"pro_{i}"
    path = HERE / "messages" / f"{key}.json"
    lock = HERE / "dispatched" / f"{key}.json"
    historical = group == "historical_pro"
    captured = HIST / "redacted_repair_capture_completions.json"
    slot = dict(id=f"{group}_{i}", cohort=group, slot=i, requested_model=model, submitted=False,
                returned=False, eligible=False, edges=[], parsed=None, archived_inputs=[],
                status="not_submitted", exclusions=[])
    expected = plan["models"][model]
    if historical:
        slot["archived_inputs"].append(desc(captured))
        row = archives[i]
        slot.update(submitted=True, status="historical_returned", returned=True)
        returned_model = row["redacted_response"].get("model")
    else:
        if lock.is_file():
            slot["archived_inputs"].append(desc(lock))
            slot.update(submitted=True, status="dispatched_no_result")
        if not path.is_file():
            slot["exclusions"].append(slot["status"])
            return slot
        slot["archived_inputs"].append(desc(path))
        try:
            row = load(path)
            if not isinstance(row, dict):
                raise ValueError("non-object capture envelope")
        except (ValueError, UnicodeError) as err:
            slot.update(status="invalid_capture_envelope", exclusions=[str(err)])
            return slot
        slot.update(status=row.get("status"), returned=row.get("status") == "returned")
        if not slot["submitted"]:
            slot["exclusions"].append("missing dispatch receipt")
        elif not all(load(lock).get(k) == row.get(k) for k in
                     ("slot", "requested_model", "rendered_prompt_hash", "expected_output_prompt_hash", "started_utc")):
            slot["exclusions"].append("dispatch receipt differs")
        if row.get("slot") != i or row.get("requested_model") != model:
            slot["exclusions"].append("wrong request slot/model in capture envelope")
        if not slot["returned"]:
            slot["exclusions"].append(str(slot["status"]))
        returned_model = row.get("model")
    slot.update(returned_model=returned_model, finish_reason=row.get("finish_reason"), usage=row.get("usage"),
                started_utc=row.get("started_utc"), ended_utc=row.get("ended_utc"), http_status=row.get("http_status"),
                exception_class=row.get("exception_class"), expected_output_prompt_hash=expected["expected_output_prompt_hash"],
                rendered_prompt_hash=row.get("rendered_prompt_hash"))
    if any(row.get(k) != expected[k] for k in ("rendered_prompt_hash", "expected_output_prompt_hash")):
        slot["exclusions"].append("instrument hash differs from frozen plan")
    if not slot["returned"]:
        return slot
    if slot["finish_reason"] != "stop":
        slot["exclusions"].append("non-stop finish (length truncation also failed old G7 capture)")
    prior, detail = inspect_content(row.get("content"), model, expected["expected_output_prompt_hash"], schema, source)
    slot["parsed"] = detail
    # Expose literally returned rows even for a rejected draw, never a repaired/projected graph.
    if isinstance(prior,dict) and isinstance(prior.get("edge_priors"),list):
        rows = prior["edge_priors"]
        slot["raw_unadjudicated"] = {
            "edge_row_count":len(rows),
            "focal_rows":[{"row_index":j, "type_as_returned":e.get("edge_type"),
                           "probability_as_returned":e.get("prior_probability")}
                          for j,e in enumerate(rows) if isinstance(e,dict)
                          and (e.get("from_achievement"),e.get("to_achievement"))==COW],
            "not_a_projection":True}
    if not detail["g7_schema_valid"]:
        slot["exclusions"].append("G7 parsing/validation failed")
    if detail["output_leakage_pattern_count"] or (historical and (row["prompt_leakage_hits"] or row["output_leakage_hits"])):
        slot["exclusions"].append("G7 leakage-pattern hit")
    if historical:
        pp = HIST / "parsed_outputs" / f"repair_prior_{i}.json"
        slot["archived_inputs"].append(desc(pp))
        if prior != load(pp):
            slot["exclusions"].append("archive raw-to-parsed mismatch")
    if slot["exclusions"]:
        return slot
    slot["eligible"] = True
    slot["edges"] = [dict(source=e["from_achievement"], target=e["to_achievement"],
                          edge_type=e["edge_type"], prior_probability=e["prior_probability"],
                          confidence=e["confidence"]) for e in prior["edge_priors"]]
    assert all(e["source"] in nodes and e["target"] in nodes for e in slot["edges"])
    return slot


def index(slot):
    return {(e["source"], e["target"]): e for e in slot["edges"]}


def view(idx, pair):
    e = idx.get(pair)
    raw = None if e is None else e["prior_probability"]
    q = FLOOR if e is None else raw
    return {"present": e is not None, "raw_probability": raw, "edge_type": e and e["edge_type"],
            "confidence": e and e["confidence"], "q": q, "active": q > .5}


def edge_set(idx, mode):
    if mode == "present":
        return set(idx)
    if mode == "typed":
        return {(a,b,e["edge_type"]) for (a,b),e in idx.items()}
    if mode == "active":
        return {k for k,e in idx.items() if e["prior_probability"] > .5}
    return {k for k,e in idx.items() if e["edge_type"] == mode}


def overlap(left, right):
    union = left | right
    return dict(intersection=len(left & right), union=len(union),
                jaccard=len(left & right)/len(union) if union else None)


def band(vals):
    return dict(n=len(vals), min=min(vals) if vals else None, max=max(vals) if vals else None,
                mean=statistics.mean(vals) if vals else None,
                sample_sd=statistics.stdev(vals) if len(vals) > 1 else None)


def compare(slots, nodes, edge_types):
    pairs = list(itertools.permutations(nodes, 2))
    indexes = {s["id"]:index(s) for s in slots if s["eligible"]}
    allsets = ("present", "typed", "active", *edge_types)
    summaries = {}
    for slot in slots:
        if not slot["eligible"]:
            continue
        idx = indexes[slot["id"]]
        slot["counts"] = {k:len(edge_set(idx,k)) for k in allsets}
        slot["active_counts_by_type"] = {t:len(edge_set(idx,t) & edge_set(idx,"active")) for t in edge_types}
        slot["raw_score_distribution_by_type"] = {t:band([e["prior_probability"] for e in idx.values() if e["edge_type"] == t]) for t in edge_types}
        slot["cow"] = view(idx,COW)
        slot["active_cow_blockers_at_empty_mask"] = [a for a,b in pairs if b == COW[1] and view(idx,(a,b))["active"]]
        slot["chain_all_20_directions"] = [{"source":a,"target":b,**view(idx,(a,b))} for a,b in itertools.permutations(CHAIN,2)]
    for group in COHORTS:
        planned = [s for s in slots if s["cohort"] == group]
        valid = [indexes[s["id"]] for s in planned if s["eligible"]]
        agg = []
        for a,b in pairs:
            vs = [view(idx,(a,b)) for idx in valid]
            rs = [v["raw_probability"] for v in vs if v["present"]]
            # The native mean uses sum(q)/3, not statistics.mean (different FP at .5).
            q = sum(v["q"] for v in vs)/3 if len(vs)==3 else None
            agg.append({"source":a,"target":b,"present_n":len(rs),"eligible_n":len(valid),
                        "active_individual_n":sum(v["active"] for v in vs),
                        "type_counts":dict(collections.Counter(v["edge_type"] for v in vs if v["present"])),
                        "scores_present_only":band(rs), "scores_after_floor":band([v["q"] for v in vs]),
                        "ensemble_q":q, "ensemble_active":None if q is None else q>.5,
                        "unanimous_soft":None if q is None else all(v["edge_type"]=="soft_facilitator" for v in vs)})
        summaries[group] = dict(planned=len(planned), submitted=sum(s["submitted"] for s in planned),
                    returned=sum(s["returned"] for s in planned), eligible=len(valid),
                    g7_parsed=sum(bool((s["parsed"] or {}).get("parse_ok")) for s in planned),
                    g7_valid=sum(bool((s["parsed"] or {}).get("g7_schema_valid")) for s in planned),
                    strict_prompt_contract=sum(bool((s["parsed"] or {}).get("strict_prompt_contract")) for s in planned),
                    n_ensemble_active=None if len(valid)!=3 else sum(e["ensemble_active"] for e in agg),
                    n_unanimous_soft=None if len(valid)!=3 else sum(e["unanimous_soft"] for e in agg),
                    n_unanimous_soft_active=None if len(valid)!=3 else sum(e["unanimous_soft"] and e["ensemble_active"] for e in agg),
                    all_462_pairs=agg)
    comparisons = []
    for (id1,l), (id2,r) in itertools.combinations(indexes.items(),2):
        common = set(l) & set(r)
        typed_agree = sum(l[p]["edge_type"] == r[p]["edge_type"] for p in common)
        comparisons.append(dict(left=id1, right=id2, sets={m:overlap(edge_set(l,m),edge_set(r,m)) for m in allsets},
              type_match_same_present={"match":typed_agree,"denominator":len(common)},
              raw_abs_delta_common_edges=band([abs(l[p]["prior_probability"]-r[p]["prior_probability"]) for p in sorted(common)]),
              abs_delta_with_floor_all462=band([abs(view(l,p)["q"]-view(r,p)["q"]) for p in pairs])))
    return summaries, comparisons


def report(slots, groups, comparisons):
    lines = ["# Nine planned prior slots: offline adjudication","",
        "May Pro and same-day Pro/Flash are separate three-request cohorts. A missing, failed or invalid slot stays in the denominator and has no projected graph. No replacement. This audit measures proposal variation, not model accuracy, edge truth, native performance or independent populations.","",
        "| Cohort | Planned | Submitted | Returned | G7 parsed | G7 valid | Eligible | Exact prompt contract | Mean active / unanimous soft (also active) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for g,d in groups.items():
        mean_info = "N/A (incomplete cohort)" if d["n_ensemble_active"] is None else f"{d['n_ensemble_active']} / {d['n_unanimous_soft']} ({d['n_unanimous_soft_active']})"
        lines.append(f"| {g} | {d['planned']} | {d['submitted']} | {d['returned']} | {d['g7_parsed']} | {d['g7_valid']} | {d['eligible']} | {d['strict_prompt_contract']} | {mean_info} |")
    lines += ["","| Slot | Returned model | Listed / active edges | Hard / soft labels | Iron sword → cow: raw type, q, active | Adjacent 5-chain forward q (A→B, B→C, C→D, D→E) |",
            "|---|---|---|---|---|---|"]
    def score(v):
        return f"{v['q']:.3f}" if v["present"] else "absent (.01)"
    for s in slots:
        if not s["eligible"]:
            lines.append(f"| {s['id']} | {s.get('returned_model')} | N/A: {', '.join(s['exclusions'])} | — | — | — |")
            continue
        c, v, idx = s["counts"], s["cow"], index(s)
        chain = ", ".join(score(view(idx,p)) for p in zip(CHAIN,CHAIN[1:]))
        lines.append(f"| {s['id']} | {s['returned_model']} | {c['present']} / {c['active']} | {c['hard_prerequisite']} / {c['soft_facilitator']} | {v['edge_type'] or 'unlisted'}, {score(v)}, {v['active']} | {chain} |")
    lines += ["","**What recurred.**"]
    for g in COHORTS:
        vv=[s for s in slots if s["cohort"]==g and s["eligible"]]
        count=lambda fn:sum(fn(s) for s in vv)
        lines.append(f"- {g}: among {len(vv)} admissible draws from 3 planned slots, {count(lambda s:s['cow']['present'])} mention the focal edge, {count(lambda s:s['cow']['edge_type']=='soft_facilitator')} label it soft, {count(lambda s:s['cow']['active'])} put it above the numeric blocking threshold, and {count(lambda s:bool(s['active_cow_blockers_at_empty_mask']))} have *any* active incoming cow blocker. All four adjacent forward chain edges are active in {count(lambda s:all(view(index(s),p)['active'] for p in zip(CHAIN,CHAIN[1:])))} admissible draws.")
    lines += ["","**Excluded slots remain visible.** These raw rows illustrate response content only. No projected probabilities, active-graph classifications, or native runs are assigned to them."]
    for s in slots:
        if s["eligible"]:
            continue
        raw=s.get("raw_unadjudicated")
        reason=", ".join((s.get("parsed") or {}).get("g7_errors",[]) or s["exclusions"])
        literal = "; no parseable typed-edge list" if not raw else f"; {raw['edge_row_count']} returned edge rows; " + (", ".join(f"focal row {e['type_as_returned']} {e['probability_as_returned']}" for e in raw["focal_rows"]) or "no focal row")
        lines.append(f"- {s['id']}: {reason}{literal}.")
    if any(not s["eligible"] and s.get("raw_unadjudicated",{}).get("focal_rows") for s in slots):
        lines += ["","A rejected response also mentions the focal edge; absence of the hard block among valid draws is not evidence that the model never proposes it. Schema noncompliance can change which outputs reach the scheduler."]
    lines += ["","Five nodes (A–E): " + " → ".join(CHAIN) + ". All 20 within-chain directions and empty-mask cow blockers are in proposals.json.",
        "","Each nonself pair retains raw presence, type and score; an unlisted edge has no raw score. Native initialization alone assigns it .01 (not zero); all edge types use alpha=10q, beta=10(1−q), eligibility barrier strictly p>.5. A language 'soft_facilitator' can thus become a numeric hard scheduler block. The soft-probe mask is unanimous soft labels, not the complement of hard labels. A cohort mean is produced only for three eligible draws, filling .01 before averaging. Self-pairs are not counted.",
        "","| Pair category | # comparisons | Listed Jaccard, mean [min,max] | Typed Jaccard, mean [min,max] | Active Jaccard, mean [min,max] |",
        "|---|---:|---|---|---|"]
    cohort = {s["id"]:s["cohort"] for s in slots}
    for a,b in itertools.combinations_with_replacement(COHORTS, 2):
        rows = [x for x in comparisons if {cohort[x["left"]],cohort[x["right"]]}=={a,b}]
        def fmt(k):
            d = band([x["sets"][k]["jaccard"] for x in rows if x["sets"][k]["jaccard"] is not None])
            return f"{d['mean']:.3f} [{d['min']:.3f},{d['max']:.3f}]" if d["n"] else "N/A"
        lines.append(f"| {a} / {b} | {len(rows)} | {fmt('present')} | {fmt('typed')} | {fmt('active')} |")
    lines += ["","Jaccard = intersection/union, undefined for two empty sets. Pair comparisons reuse draws and cannot be treated as independent replications. Per-type sets, agreement on shared pairs, raw-score dispersion and the separate floor-imputed numeric dispersion appear in comparisons.json; cohort edge counts/means are in cohorts.json.",
        "","Parsing reproduces historical extraction (outer fences/preamble may be tolerated), followed by the original G7 custom validator. Duplicate directed row pairs (even across types) fail G7; duplicate JSON object keys follow the old last-key behavior but are flagged separately. JSON-only, unexpected fields, exact self-reported model/hash, and duplicate keys are reported separately from G7 validity. Non-stop captures, leakage-pattern hits, unattributable envelopes and schema failures are not used for dynamics. Groups follow the requested model; the service-returned model ID is retained separately.",
        "","A fixed-trace sensitivity check can replay the same logged tied first-hit batches for each admissible prior, with the original paired rule and then the one-sided audit (eligibility strictly at episode start); report active-set crossings and newly introduced blockers. Such a replay is not native reacquisition, behavior replication or an efficacy trial.",""]
    return "\n".join(lines)


def main():
    schema,source,nodes = load(SCHEMAFILE),load(SOURCEFILE),load(NODEFILE)["nodes"]
    assert len(nodes) == 22 and set(nodes)==set(source["achievement_ids"])
    plan = load(HERE/"request_plan.json")
    archives = {r["completion_index"]:r for r in load(HIST/"redacted_repair_capture_completions.json")}
    slots = [inspect_slot(g,i,plan,archives,nodes,schema,source) for g in COHORTS for i in (1,2,3)]
    groups, pairs = compare(slots,nodes,schema["$defs"]["edge_type"]["enum"])
    dest = HERE/"analysis"
    dest.mkdir(exist_ok=True)
    inputs = [HERE/"analyze.py", HERE/"request_plan.json", HERE/"PROTOCOL.md", SCRIPTS/"parse_validate_graph_prior_output_v1.py",
              SCRIPTS/"run_g6_llm_prior_capture_pilot_v1.py", SCHEMAFILE,SOURCEFILE,NODEFILE,
              HERE.parent/"native_witness/run_witness.py", ROOT/"revision_neucom_20261117/experiments/real_priors/downstream_sensitivity.py"]
    for name, value in (("proposals",dict(version=1,nodes=nodes,slots=slots,inputs=list(map(desc,inputs)))),
                        ("cohorts",groups),("comparisons",pairs)):
        output(dest/(name+".json"),json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    output(dest/"RESULTS.md",report(slots,groups,pairs))
    for g,v in groups.items():
        print(g, {k:v[k] for k in ("submitted","returned","g7_valid","eligible","n_ensemble_active","n_unanimous_soft")})


if __name__ == "__main__":
    main()
