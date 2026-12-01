"""Fixed six-slot prompt interpretation experiment; no outcome-based retries."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, build_opener

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / "revision_neucom_20261118_extension/experiments/deepseek_flash"
ADDITION = ("Reserve hard_prerequisite for cases in which the target cannot be achieved without the source. "
            "If the source can make the target easier but is not required, use soft_facilitator; "
            "keep confidence in that classification separate from necessity.")
MODEL = "deepseek-v4-pro"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


capture = module("previous_capture", PREVIOUS / "capture.py")
inspect = module("previous_analysis", PREVIOUS / "analyze.py")


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def prepare():
    g, old = capture.g, capture.old
    manual = g.MANUAL_CONTEXT_PATH.read_text(encoding="utf-8")
    nodes = json.dumps(g.load_json(g.ACHIEVEMENTS_PATH)["achievement_ids"], ensure_ascii=False, indent=2)
    base = old.PROMPT_PATH.read_text(encoding="utf-8").replace("{{MANUAL_CONTEXT}}", manual).replace("{{ACHIEVEMENT_ID_ENUM_JSON}}", nodes)
    assert base.count(MODEL) == 1
    baseline = capture.prepare()[0][MODEL]
    variants = {}
    for arm, source in (("control", base), ("necessity", base + "\n\n" + ADDITION + "\n")):
        inner = g.sha256_text(source)
        rendered = source.replace("sha256:TO_BE_FILLED_BY_CAPTURE_SCRIPT", inner)
        assert not g.leakage_hits(rendered)
        body = dict(baseline[0])
        body["messages"] = [dict(role="system", content=capture.SYSTEM), dict(role="user", content=rendered)]
        variants[arm] = dict(body=body, expected_output_prompt_hash=inner,
                             rendered_prompt_hash=g.sha256_text(rendered))
    assert variants["control"]["body"] == baseline[0]
    assert variants["control"]["expected_output_prompt_hash"] == baseline[1]
    assert variants["control"]["rendered_prompt_hash"] == baseline[2]
    assert {k:v for k,v in variants["control"]["body"].items() if k != "messages"} == {k:v for k,v in variants["necessity"]["body"].items() if k != "messages"}
    return dict(requested_slots=6, slots_per_arm=3, model=MODEL, max_concurrent=3,
                added_instruction=ADDITION, retry_failed_or_invalid_slots=False,
                output_token_ceiling_per_request=32768, variants=variants,
                purpose="Sensitivity of relation labels and downstream edge projection to an explicit necessity/helpfulness instruction; not factual graph accuracy or neural repair.")


def capture_one(job, plan, key):
    arm, number = job
    tag = f"{arm}_{number}"
    dispatched = HERE / "dispatched" / (tag + ".json")
    result = HERE / "messages" / (tag + ".json")
    if dispatched.exists() or result.exists():
        print(tag, "already dispatched; not repeated", flush=True)
        return
    request_plan = plan["variants"][arm]
    row = dict(id=tag, arm=arm, slot=number, requested_model=MODEL, started_utc=utc(),
               expected_output_prompt_hash=request_plan["expected_output_prompt_hash"],
               rendered_prompt_hash=request_plan["rendered_prompt_hash"])
    dispatched.parent.mkdir(parents=True, exist_ok=True)
    with dispatched.open("x", encoding="utf-8") as stream:
        json.dump(row, stream)
    request = Request(capture.URL, data=json.dumps(request_plan["body"]).encode(),
                      headers={"Content-Type":"application/json", "Authorization":"Bearer " + key}, method="POST")
    try:
        with build_opener(capture.NoRedirect()).open(request, timeout=900) as response:
            raw = json.loads(response.read())
        choice = raw["choices"][0]
        row.update(status="returned", returned_model=raw.get("model"), response_id=raw.get("id"),
                   server_created=raw.get("created"), finish_reason=choice.get("finish_reason"),
                   usage=raw.get("usage"), content=choice["message"].get("content") or "")
    except HTTPError as error:
        row.update(status="http_error", http_status=error.code)
    except Exception as error:
        row.update(status="unreturned", exception_class=type(error).__name__)
    row["ended_utc"] = utc()
    save(result, row)
    print(tag, row["status"], row.get("finish_reason"), flush=True)


def analyze(plan):
    schema = inspect.load(inspect.SCHEMAFILE)
    source = inspect.load(inspect.SOURCEFILE)
    slots = []
    for number in (1, 2, 3):
        for arm in ("control", "necessity"):
            tag = f"{arm}_{number}"
            path = HERE / "messages" / (tag + ".json")
            slot = dict(id=tag, arm=arm, eligible=False, status="not_returned")
            if not path.exists():
                slots.append(slot)
                continue
            row = inspect.load(path)
            slot.update(status=row["status"], returned_model=row.get("returned_model"), usage=row.get("usage"),
                        archived_inputs=[f"dispatched/{tag}.json", f"messages/{tag}.json", "request_plan.json"])
            value, diagnostics = inspect.inspect_content(row.get("content"), MODEL,
                plan["variants"][arm]["expected_output_prompt_hash"], schema, source)
            slot["diagnostics"] = diagnostics
            slot["eligible"] = bool(row["status"] == "returned" and row.get("finish_reason") == "stop"
                                     and diagnostics["g7_schema_valid"] and not diagnostics["output_leakage_pattern_count"])
            if isinstance(value, dict) and isinstance(value.get("edge_priors"), list):
                slot["raw_focal_rows"] = [e for e in value["edge_priors"] if isinstance(e, dict)
                    and (e.get("from_achievement"),e.get("to_achievement")) == inspect.COW]
            if slot["eligible"]:
                edges = value["edge_priors"]
                # Historical raw projection ignores the relation label entirely.
                active = [e for e in edges if e["prior_probability"] > .5]
                raw_set = {(e["from_achievement"],e["to_achievement"]) for e in active}
                hard_set = {(e["from_achievement"],e["to_achievement"]) for e in active if e["edge_type"] == "hard_prerequisite"}
                slot.update(active_edges=len(raw_set), active_soft_facilitator_edges=sum(e["edge_type"] == "soft_facilitator" for e in active),
                            hard_only_active_edges=len(hard_set), raw_vs_hard_only_symmetric_difference=[list(p) for p in sorted(raw_set ^ hard_set)],
                            hard_only_projection_is_diagnostic=True, parsed_prior=value)
            slots.append(slot)
    result = dict(requested_slots=6, slots=slots,
        eligible_by_arm={arm:sum(s["eligible"] for s in slots if s["arm"]==arm) for arm in ("control","necessity")},
        complete=all((HERE/"messages"/f"{arm}_{number}.json").exists() for number in (1,2,3) for arm in ("control","necessity")))
    save(HERE / "analysis.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    plan = prepare()
    plan_path = HERE / "request_plan.json"
    if plan_path.exists():
        assert inspect.load(plan_path) == plan, "Existing fixed protocol differs"
    else:
        save(plan_path, plan)
    if args.run:
        key = os.environ.get("DEEPSEEK_API_KEY") or capture.g.read_key()
        jobs = [(arm, number) for number in (1,2,3) for arm in ("control","necessity")]
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda job: capture_one(job, plan, key), jobs))
    if args.run or args.analyze:
        result = analyze(plan)
        print(json.dumps({k:result[k] for k in ("complete","eligible_by_arm")}))
    else:
        print("Offline preflight PASS: six fixed slots, unchanged control, one instruction-only contrast; no requests sent.")
