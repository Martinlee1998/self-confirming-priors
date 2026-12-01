"""Run the bounded G6 DeepSeek graph-prior capture pilot."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
KEY_PATH = Path(r"./deepseek_api_key.md")
MANUAL_CONTEXT_PATH = ROOT / "experiments" / "alpagd_rl" / "sources" / "crafter_manual_context_v1.md"
ACHIEVEMENTS_PATH = ROOT / "experiments" / "alpagd_rl" / "sources" / "crafter_achievements_v1.json"
MANIFEST_PATH = ROOT / "experiments" / "alpagd_rl" / "prompts" / "alpagd_llm_prior_capture_prompt_manifest_v1.json"
PROVIDER_PATH = ROOT / "experiments" / "alpagd_rl" / "providers" / "alpagd_deepseek_capture_provider_plan_v1.json"
REDACTION_PATH = ROOT / "experiments" / "alpagd_rl" / "policies" / "alpagd_llm_capture_redaction_policy_v1.json"
RESULT_DIR = ROOT / "results" / "alpagd_g6_llm_prior_capture_pilot_v1"
PARSED_DIR = RESULT_DIR / "parsed_prior_outputs"
REDACTED_COMPLETIONS_PATH = RESULT_DIR / "redacted_completions.json"
CAPTURE_MANIFEST_PATH = RESULT_DIR / "capture_manifest.json"


FORBIDDEN_LEAKAGE_PATTERNS = [
    r"(?i)oracle graph",
    r"(?i)posterior graph",
    r"(?i)data-only graph",
    r"(?i)held-out evaluation",
    r"(?i)training curve",
    r"(?i)policy success",
    r"(?i)policy failure",
    r"(?i)Authorization:\s*Bearer",
    r"sk-[A-Za-z0-9_-]{12,}",
]


@dataclass
class CapturePlan:
    provider: str
    model: str
    base_url: str
    thinking: dict[str, Any]
    reasoning_effort: str
    stream: bool
    completions_per_variant: int
    max_tokens: int
    cost_cap_usd: float


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def read_key() -> str:
    if not KEY_PATH.exists():
        raise RuntimeError("DeepSeek key file is missing")
    text = KEY_PATH.read_text(encoding="utf-8").strip()
    sk_like = re.findall(r"sk-[A-Za-z0-9_-]+", text)
    if sk_like:
        return sk_like[0].strip()
    candidates = []

    def clean_candidate(value: str) -> str:
        value = value.strip().strip("`").strip().strip('"').strip("'").strip()
        value = value.rstrip("`").rstrip(".").strip()
        return value

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("```"):
            continue
        stripped = clean_candidate(stripped)
        if ":" in stripped and len(stripped.split(":", 1)[1].strip()) >= 12:
            candidates.append(clean_candidate(stripped.split(":", 1)[1]))
        elif "=" in stripped and len(stripped.split("=", 1)[1].strip()) >= 12:
            candidates.append(clean_candidate(stripped.split("=", 1)[1]))
        elif len(stripped) >= 12:
            candidates.append(clean_candidate(stripped))
    if not candidates:
        raise RuntimeError("DeepSeek key file did not contain a usable non-empty value")
    return candidates[0]


def render_prompt(template_path: Path, manual_context: str, achievement_json: str) -> tuple[str, str, str]:
    template = template_path.read_text(encoding="utf-8")
    base = template.replace("{{MANUAL_CONTEXT}}", manual_context)
    base = base.replace("{{ACHIEVEMENT_LIST_JSON}}", achievement_json)
    source_payload_hash = sha256_text(base)
    rendered = base.replace("sha256:TO_BE_FILLED_BY_CAPTURE_SCRIPT", source_payload_hash)
    rendered_hash = sha256_text(rendered)
    return rendered, source_payload_hash, rendered_hash


def extract_json_text(content: str) -> str:
    stripped = content.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def leakage_hits(text: str) -> list[str]:
    hits = []
    for pattern in FORBIDDEN_LEAKAGE_PATTERNS:
        if re.search(pattern, text):
            hits.append(pattern)
    return hits


def redact_response(raw: dict[str, Any]) -> dict[str, Any]:
    redacted = json.loads(json.dumps(raw))
    for choice in redacted.get("choices", []):
        message = choice.get("message", {})
        if "reasoning_content" in message:
            message["reasoning_content"] = "[REDACTED_REASONING_CONTENT]"
    return redacted


def estimate_cost_usd(usage: dict[str, Any]) -> float | None:
    if not usage:
        return None
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if not isinstance(prompt_tokens, int) or not isinstance(completion_tokens, int):
        return None
    cache_hit = usage.get("prompt_cache_hit_tokens", 0)
    if not isinstance(cache_hit, int):
        cache_hit = 0
    cache_miss = max(prompt_tokens - cache_hit, 0)
    return (cache_hit * 0.003625 + cache_miss * 0.435 + completion_tokens * 0.87) / 1_000_000


def call_deepseek(plan: CapturePlan, key: str, prompt: str) -> dict[str, Any]:
    url = plan.base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": plan.model,
        "messages": [
            {
                "role": "system",
                "content": "Return JSON only. Provide a fallible achievement dependency graph prior, not final graph truth.",
            },
            {"role": "user", "content": prompt},
        ],
        "thinking": plan.thinking,
        "reasoning_effort": plan.reasoning_effort,
        "stream": plan.stream,
        "max_tokens": plan.max_tokens,
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=240) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        _ = exc.read()
        raise RuntimeError(f"DeepSeek HTTP {exc.code}: provider error body redacted") from exc


def main() -> int:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    PARSED_DIR.mkdir(parents=True, exist_ok=True)

    provider = load_json(PROVIDER_PATH)
    manifest = load_json(MANIFEST_PATH)
    _redaction_policy = load_json(REDACTION_PATH)
    manual_context = MANUAL_CONTEXT_PATH.read_text(encoding="utf-8")
    achievement_json = json.dumps(load_json(ACHIEVEMENTS_PATH), ensure_ascii=False, indent=2)

    plan = CapturePlan(
        provider=provider["provider"],
        model=provider["model"],
        base_url=provider["api_base_url"],
        thinking=provider["thinking"],
        reasoning_effort=provider["reasoning_effort"],
        stream=provider["stream"],
        completions_per_variant=provider["completions_per_variant"],
        max_tokens=min(int(provider["max_tokens_per_completion"]), 8192),
        cost_cap_usd=float(provider["cost_cap_usd"]),
    )

    key = os.environ.get("DEEPSEEK_API_KEY") or read_key()

    completions: list[dict[str, Any]] = []
    api_call_count = 0
    total_estimated_cost = 0.0
    finish_reason_histogram: dict[str, int] = {}

    for prompt_entry in manifest["prompt_templates"]:
        variant = prompt_entry["variant"]
        template_path = ROOT / prompt_entry["path"]
        rendered_prompt, expected_output_prompt_hash, rendered_prompt_hash = render_prompt(
            template_path, manual_context, achievement_json
        )
        prompt_leakage = leakage_hits(rendered_prompt)
        if prompt_leakage:
            raise RuntimeError(f"Prompt leakage detected for variant {variant}: {prompt_leakage}")

        for completion_index in range(1, plan.completions_per_variant + 1):
            api_call_count += 1
            started = time.time()
            raw = call_deepseek(plan, key, rendered_prompt)
            elapsed_seconds = time.time() - started
            raw_bytes = json.dumps(raw, ensure_ascii=False, sort_keys=True).encode("utf-8")
            raw_hash = sha256_bytes(raw_bytes)

            choice = raw.get("choices", [{}])[0]
            message = choice.get("message", {})
            content = message.get("content") or ""
            finish_reason = choice.get("finish_reason", "unknown")
            finish_reason_histogram[finish_reason] = finish_reason_histogram.get(finish_reason, 0) + 1
            usage = raw.get("usage", {})
            estimated_cost = estimate_cost_usd(usage)
            if estimated_cost is not None:
                total_estimated_cost += estimated_cost

            parsed_status = "UNPARSED"
            parsed_path = None
            parse_error = None
            extracted_json = extract_json_text(content)
            try:
                parsed = json.loads(extracted_json)
                parsed_status = "JSON_PARSED"
                parsed_path = PARSED_DIR / f"prior_variant_{variant}_{completion_index}.json"
                save_json(parsed_path, parsed)
            except json.JSONDecodeError as exc:
                parse_error = str(exc)

            output_leakage = leakage_hits(content)

            completions.append(
                {
                    "variant": variant,
                    "completion_index": completion_index,
                    "template_path": prompt_entry["path"],
                    "template_sha256": prompt_entry["sha256"],
                    "expected_output_prompt_hash": expected_output_prompt_hash,
                    "rendered_prompt_hash": rendered_prompt_hash,
                    "raw_response_sha256": raw_hash,
                    "finish_reason": finish_reason,
                    "elapsed_seconds": round(elapsed_seconds, 3),
                    "usage": usage,
                    "estimated_cost_usd": estimated_cost,
                    "parse_status": parsed_status,
                    "parse_error": parse_error,
                    "parsed_path": str(parsed_path.relative_to(ROOT)).replace("\\", "/") if parsed_path else None,
                    "prompt_leakage_hits": prompt_leakage,
                    "output_leakage_hits": output_leakage,
                    "content": content,
                    "redacted_response": redact_response(raw),
                }
            )
            save_json(REDACTED_COMPLETIONS_PATH, completions)

    failure_reasons = []
    if len(completions) != provider["planned_completion_count"]:
        failure_reasons.append("completion count mismatch")
    if any(not item["content"].strip() for item in completions):
        failure_reasons.append("empty output content")
    if any(item["prompt_leakage_hits"] or item["output_leakage_hits"] for item in completions):
        failure_reasons.append("leakage detected")
    if total_estimated_cost > plan.cost_cap_usd:
        failure_reasons.append("cost cap exceeded")

    decision = "PASS" if not failure_reasons else "FAIL"
    capture_manifest = {
        "gate_id": "alpagd_g6_llm_prior_capture_pilot_v1",
        "decision": decision,
        "failure_reasons": failure_reasons,
        "provider": plan.provider,
        "model": plan.model,
        "thinking_enabled": plan.thinking.get("type") == "enabled",
        "reasoning_effort": plan.reasoning_effort,
        "api_call_count": api_call_count,
        "completion_count": len(completions),
        "planned_completion_count": provider["planned_completion_count"],
        "finish_reason_histogram": finish_reason_histogram,
        "total_estimated_cost_usd": total_estimated_cost,
        "cost_cap_usd": plan.cost_cap_usd,
        "cost_cap_exceeded": total_estimated_cost > plan.cost_cap_usd,
        "parse_status_counts": {
            status: sum(1 for item in completions if item["parse_status"] == status)
            for status in sorted({item["parse_status"] for item in completions})
        },
        "redacted_completions_path": str(REDACTED_COMPLETIONS_PATH.relative_to(ROOT)).replace("\\", "/"),
        "parsed_output_dir": str(PARSED_DIR.relative_to(ROOT)).replace("\\", "/"),
        "raw_responses_stored": False,
        "reasoning_content_stored": False,
        "provider_key_read_count": 1,
        "training_run_count": 0,
        "environment_rollout_count": 0,
        "checkpoint_written": False,
    }
    save_json(CAPTURE_MANIFEST_PATH, capture_manifest)
    print("G6_CAPTURE_" + decision)
    print(json.dumps({k: capture_manifest[k] for k in ["api_call_count", "completion_count", "total_estimated_cost_usd", "parse_status_counts"]}, indent=2))
    return 0 if decision == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
