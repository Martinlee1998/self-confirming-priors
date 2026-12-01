"""Six fresh graph proposals for the common native-policy comparison."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = ROOT / "revision_neucom_20261118_extension/experiments/deepseek_flash"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


capture = module("round3_existing_capture", PREVIOUS / "capture.py")
analysis = module("round3_existing_parser", PREVIOUS / "analyze.py")


def prepare():
    items, _ = capture.prepare()
    return items, {
        "planned_slots": 6,
        "slots_per_model": 3,
        "max_concurrent": 3,
        "retry_failed_or_invalid_slots": False,
        "purpose": "New independent proposals for matched type-aware initialization and neural closed-loop tests, using the unchanged archived manual and schema.",
        "selection": "Every returned slot is retained. All eligible proposals enter the prespecified comparison, including those with no focal blocker. No outcome-based replacements.",
        "models": {
            k: {"body": v[0], "expected_output_prompt_hash": v[1], "rendered_prompt_hash": v[2]}
            for k, v in items.items()
        },
    }


def summarize(plan):
    schema = analysis.load(analysis.SCHEMAFILE)
    source = analysis.load(analysis.SOURCEFILE)
    slots = []
    for model in (capture.FLASH, capture.PRO):
        for number in (1, 2, 3):
            tag = str(number) if model == capture.FLASH else "pro_" + str(number)
            path = HERE / "messages" / (tag + ".json")
            slot = dict(id=tag, requested_model=model, eligible=False, status="not_returned")
            if path.exists():
                row = analysis.load(path)
                value, diagnostics = analysis.inspect_content(
                    row.get("content"), model,
                    plan["models"][model]["expected_output_prompt_hash"], schema, source)
                slot.update(status=row["status"], returned_model=row.get("model"),
                            finish_reason=row.get("finish_reason"), usage=row.get("usage"),
                            diagnostics=diagnostics)
                slot["eligible"] = bool(row["status"] == "returned" and row.get("finish_reason") == "stop"
                                        and diagnostics["g7_schema_valid"]
                                        and not diagnostics["output_leakage_pattern_count"])
                if slot["eligible"]:
                    slot["parsed_prior"] = value
                    edges = value["edge_priors"]
                    slot["active_edges"] = sum(e["prior_probability"] > .5 for e in edges)
                    slot["active_soft_edges"] = sum(e["prior_probability"] > .5 and e["edge_type"] == "soft_facilitator" for e in edges)
                    slot["focal_rows"] = [e for e in edges if (e["from_achievement"], e["to_achievement"]) == analysis.COW]
                    capture.save(HERE / "parsed" / (tag + ".json"), value)
            slots.append(slot)
    result = dict(planned_slots=6, complete=all(s["status"] != "not_returned" for s in slots), slots=slots)
    capture.save(HERE / "analysis.json", result)
    print(json.dumps({"complete": result["complete"], "eligible": sum(s["eligible"] for s in slots),
                      "slots": [{k: s.get(k) for k in ("id", "status", "eligible", "active_edges", "active_soft_edges")} for s in slots]}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    items, plan = prepare()
    plan_path = HERE / "request_plan.json"
    if plan_path.exists():
        assert analysis.load(plan_path) == plan, "The fixed cohort protocol has changed"
    else:
        capture.save(plan_path, plan)
    capture.HERE = HERE
    if args.run:
        key = os.environ.get("DEEPSEEK_API_KEY") or capture.g.read_key()
        jobs = [(model, number) for number in (1, 2, 3) for model in (capture.FLASH, capture.PRO)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda job: capture.capture(job, items, key), jobs))
    if args.run or args.analyze:
        summarize(plan)
    else:
        print("Preflight: six fixed slots, unchanged public manual/schema, no API requests sent.")


if __name__ == "__main__":
    main()
