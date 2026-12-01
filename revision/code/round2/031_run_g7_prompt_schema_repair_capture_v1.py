"""Capture strict prompt-schema repair outputs for G7."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import run_g6_llm_prior_capture_pilot_v1 as g6  # noqa: E402


PROMPT_PATH = g6.ROOT / "experiments" / "alpagd_rl" / "prompts" / "alpagd_llm_prior_capture_prompt_schema_repair_v1.md"
MANIFEST_PATH = g6.ROOT / "experiments" / "alpagd_rl" / "prompts" / "alpagd_llm_prior_capture_prompt_schema_repair_manifest_v1.json"
RESULT_DIR = g6.ROOT / "results" / "alpagd_g7_prompt_schema_repair_capture_v1"
PARSED_DIR = RESULT_DIR / "parsed_outputs"
COMPLETIONS_PATH = RESULT_DIR / "redacted_repair_capture_completions.json"
MANIFEST_OUT_PATH = RESULT_DIR / "capture_manifest.json"
MAX_TOKENS = 32768
PLANNED_COMPLETIONS = 3
COST_CAP_USD = 3.0


def render_repair_prompt(manual_context: str, achievement_enum_json: str) -> tuple[str, str, str]:
    template = PROMPT_PATH.read_text(encoding="utf-8")
    base = template.replace("{{MANUAL_CONTEXT}}", manual_context)
    base = base.replace("{{ACHIEVEMENT_ID_ENUM_JSON}}", achievement_enum_json)
    source_payload_hash = g6.sha256_text(base)
    rendered = base.replace("sha256:TO_BE_FILLED_BY_CAPTURE_SCRIPT", source_payload_hash)
    rendered_hash = g6.sha256_text(rendered)
    return rendered, source_payload_hash, rendered_hash


def main() -> int:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    provider = g6.load_json(g6.PROVIDER_PATH)
    _manifest = g6.load_json(MANIFEST_PATH)
    manual_context = g6.MANUAL_CONTEXT_PATH.read_text(encoding="utf-8")
    achievement_ids = g6.load_json(g6.ACHIEVEMENTS_PATH)["achievement_ids"]
    achievement_enum_json = json.dumps(achievement_ids, ensure_ascii=False, indent=2)
    rendered_prompt, expected_output_prompt_hash, rendered_prompt_hash = render_repair_prompt(
        manual_context, achievement_enum_json
    )
    prompt_leakage = g6.leakage_hits(rendered_prompt)
    if prompt_leakage:
        raise RuntimeError(f"Prompt leakage detected: {prompt_leakage}")

    plan = g6.CapturePlan(
        provider=provider["provider"],
        model=provider["model"],
        base_url=provider["api_base_url"],
        thinking=provider["thinking"],
        reasoning_effort=provider["reasoning_effort"],
        stream=provider["stream"],
        completions_per_variant=PLANNED_COMPLETIONS,
        max_tokens=MAX_TOKENS,
        cost_cap_usd=COST_CAP_USD,
    )
    key = g6.read_key()

    completions = []
    total_cost = 0.0
    finish_histogram: dict[str, int] = {}
    for completion_index in range(1, PLANNED_COMPLETIONS + 1):
        started = time.time()
        raw = g6.call_deepseek(plan, key, rendered_prompt)
        elapsed_seconds = time.time() - started
        raw_bytes = json.dumps(raw, ensure_ascii=False, sort_keys=True).encode("utf-8")
        raw_hash = g6.sha256_bytes(raw_bytes)
        choice = raw.get("choices", [{}])[0]
        message = choice.get("message", {})
        content = message.get("content") or ""
        finish_reason = choice.get("finish_reason", "unknown")
        finish_histogram[finish_reason] = finish_histogram.get(finish_reason, 0) + 1
        usage = raw.get("usage", {})
        estimated_cost = g6.estimate_cost_usd(usage)
        if estimated_cost is not None:
            total_cost += estimated_cost

        parsed_status = "UNPARSED"
        parsed_path = None
        parse_error = None
        try:
            parsed = json.loads(g6.extract_json_text(content))
            parsed_status = "JSON_PARSED"
            parsed_path = PARSED_DIR / f"repair_prior_{completion_index}.json"
            g6.save_json(parsed_path, parsed)
        except json.JSONDecodeError as exc:
            parse_error = str(exc)

        completions.append(
            {
                "variant": "schema_repair_v1",
                "completion_index": completion_index,
                "template_path": str(PROMPT_PATH.relative_to(g6.ROOT)).replace("\\", "/"),
                "expected_output_prompt_hash": expected_output_prompt_hash,
                "rendered_prompt_hash": rendered_prompt_hash,
                "raw_response_sha256": raw_hash,
                "finish_reason": finish_reason,
                "elapsed_seconds": round(elapsed_seconds, 3),
                "usage": usage,
                "estimated_cost_usd": estimated_cost,
                "parse_status": parsed_status,
                "parse_error": parse_error,
                "parsed_path": str(parsed_path.relative_to(g6.ROOT)).replace("\\", "/") if parsed_path else None,
                "prompt_leakage_hits": prompt_leakage,
                "output_leakage_hits": g6.leakage_hits(content),
                "content": content,
                "redacted_response": g6.redact_response(raw),
            }
        )
        g6.save_json(COMPLETIONS_PATH, completions)

    failure_reasons = []
    if len(completions) != PLANNED_COMPLETIONS:
        failure_reasons.append("completion count mismatch")
    if any(item["finish_reason"] == "length" for item in completions):
        failure_reasons.append("length truncation")
    if any(not item["content"].strip() for item in completions):
        failure_reasons.append("empty output content")
    if any(item["parse_status"] != "JSON_PARSED" for item in completions):
        failure_reasons.append("json parse failure")
    if any(item["prompt_leakage_hits"] or item["output_leakage_hits"] for item in completions):
        failure_reasons.append("leakage detected")
    if total_cost > COST_CAP_USD:
        failure_reasons.append("cost cap exceeded")

    decision = "PASS" if not failure_reasons else "FAIL"
    capture_manifest = {
        "gate_id": "alpagd_g7_prompt_schema_repair_capture_v1",
        "decision": decision,
        "failure_reasons": failure_reasons,
        "provider": plan.provider,
        "model": plan.model,
        "thinking_enabled": True,
        "reasoning_effort": plan.reasoning_effort,
        "api_call_count": len(completions),
        "provider_key_read_count": 1,
        "completion_count": len(completions),
        "planned_completion_count": PLANNED_COMPLETIONS,
        "finish_reason_histogram": finish_histogram,
        "parse_status_counts": {
            status: sum(1 for item in completions if item["parse_status"] == status)
            for status in sorted({item["parse_status"] for item in completions})
        },
        "total_estimated_cost_usd": total_cost,
        "cost_cap_usd": COST_CAP_USD,
        "cost_cap_exceeded": total_cost > COST_CAP_USD,
        "redacted_completions_path": str(COMPLETIONS_PATH.relative_to(g6.ROOT)).replace("\\", "/"),
        "parsed_output_dir": str(PARSED_DIR.relative_to(g6.ROOT)).replace("\\", "/"),
        "raw_responses_stored": False,
        "reasoning_content_stored": False,
        "training_run_count": 0,
        "environment_rollout_count": 0,
        "checkpoint_written": False,
    }
    g6.save_json(MANIFEST_OUT_PATH, capture_manifest)
    print("G7_REPAIR_CAPTURE_" + decision)
    print(json.dumps({k: capture_manifest[k] for k in ["api_call_count", "completion_count", "total_estimated_cost_usd", "parse_status_counts"]}, indent=2))
    return 0 if decision == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
