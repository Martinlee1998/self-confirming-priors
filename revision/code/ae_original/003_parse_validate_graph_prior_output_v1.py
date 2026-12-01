"""Parse and validate ALPAGD-RL graph-prior JSON outputs using stdlib only."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
SCHEMA_PATH = ROOT / "experiments" / "alpagd_rl" / "schemas" / "alpagd_graph_prior_schema_v1.json"
SOURCE_PATH = ROOT / "experiments" / "alpagd_rl" / "sources" / "crafter_achievements_v1.json"


PROMPT_HASH_RE = re.compile(r"^sha256:[a-f0-9]{64}$|^sha256:TO_BE_FILLED_BY_CAPTURE_SCRIPT$")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_probability(value: Any, field: str, errors: list[str]) -> None:
    require(is_number(value), f"{field} must be numeric", errors)
    if is_number(value):
        require(0.01 <= float(value) <= 0.99, f"{field} must be in [0.01, 0.99]", errors)


def validate_confidence(value: Any, field: str, errors: list[str]) -> None:
    require(is_number(value), f"{field} must be numeric", errors)
    if is_number(value):
        require(0.0 <= float(value) <= 1.0, f"{field} must be in [0.0, 1.0]", errors)


def validate_nonempty_string(value: Any, field: str, errors: list[str]) -> None:
    require(isinstance(value, str) and bool(value.strip()), f"{field} must be a nonempty string", errors)


def validate_prior(prior: dict[str, Any], schema: dict[str, Any], source: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    achievements = source["achievement_ids"]
    achievement_set = set(achievements)
    edge_types = set(schema["$defs"]["edge_type"]["enum"])

    required_top = [
        "schema_version",
        "provider_model",
        "prompt_hash",
        "environment",
        "source_context_id",
        "node_priors",
        "edge_priors",
        "global_uncertainty_note",
    ]
    for field in required_top:
        require(field in prior, f"missing top-level field: {field}", errors)

    require(prior.get("schema_version") == "alpagd_graph_prior_schema_v1", "schema_version mismatch", errors)
    require(prior.get("environment") == "Crafter", "environment mismatch", errors)
    require(prior.get("source_context_id") == "crafter_achievements_v1", "source_context_id mismatch", errors)
    validate_nonempty_string(prior.get("provider_model"), "provider_model", errors)
    require(isinstance(prior.get("prompt_hash"), str) and bool(PROMPT_HASH_RE.match(prior.get("prompt_hash", ""))), "prompt_hash invalid", errors)
    validate_nonempty_string(prior.get("global_uncertainty_note"), "global_uncertainty_note", errors)

    node_priors = prior.get("node_priors")
    require(isinstance(node_priors, list), "node_priors must be a list", errors)
    if isinstance(node_priors, list):
        require(len(node_priors) == len(achievements), f"node_priors must contain {len(achievements)} entries", errors)
        seen_nodes: set[str] = set()
        for idx, node in enumerate(node_priors):
            prefix = f"node_priors[{idx}]"
            require(isinstance(node, dict), f"{prefix} must be object", errors)
            if not isinstance(node, dict):
                continue
            achievement_id = node.get("achievement_id")
            require(achievement_id in achievement_set, f"{prefix}.achievement_id invalid", errors)
            if achievement_id in seen_nodes:
                errors.append(f"duplicate node prior: {achievement_id}")
            if isinstance(achievement_id, str):
                seen_nodes.add(achievement_id)
            for field in ["name", "description", "rationale", "uncertainty_note"]:
                validate_nonempty_string(node.get(field), f"{prefix}.{field}", errors)
            validate_probability(node.get("prior_relevance_probability"), f"{prefix}.prior_relevance_probability", errors)
            validate_confidence(node.get("confidence"), f"{prefix}.confidence", errors)
        missing_nodes = sorted(achievement_set - seen_nodes)
        require(not missing_nodes, f"missing node priors: {missing_nodes}", errors)

    edge_priors = prior.get("edge_priors")
    require(isinstance(edge_priors, list), "edge_priors must be a list", errors)
    if isinstance(edge_priors, list):
        seen_edges: set[tuple[str, str]] = set()
        for idx, edge in enumerate(edge_priors):
            prefix = f"edge_priors[{idx}]"
            require(isinstance(edge, dict), f"{prefix} must be object", errors)
            if not isinstance(edge, dict):
                continue
            source_id = edge.get("from_achievement")
            target_id = edge.get("to_achievement")
            require(source_id in achievement_set, f"{prefix}.from_achievement invalid", errors)
            require(target_id in achievement_set, f"{prefix}.to_achievement invalid", errors)
            require(source_id != target_id, f"{prefix} self-edge is not allowed", errors)
            if isinstance(source_id, str) and isinstance(target_id, str):
                key = (source_id, target_id)
                if key in seen_edges:
                    errors.append(f"duplicate edge prior: {source_id}->{target_id}")
                seen_edges.add(key)
            require(edge.get("edge_type") in edge_types, f"{prefix}.edge_type invalid", errors)
            validate_probability(edge.get("prior_probability"), f"{prefix}.prior_probability", errors)
            validate_confidence(edge.get("confidence"), f"{prefix}.confidence", errors)
            for field in ["rationale", "uncertainty_note", "known_counterexample_possibility"]:
                validate_nonempty_string(edge.get(field), f"{prefix}.{field}", errors)

    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("prior_json", type=Path)
    args = parser.parse_args()

    schema = load_json(SCHEMA_PATH)
    source = load_json(SOURCE_PATH)
    prior = load_json(args.prior_json)

    if not isinstance(prior, dict):
        raise SystemExit("top-level prior output must be an object")

    errors = validate_prior(prior, schema, source)
    if errors:
        print("GRAPH_PRIOR_OUTPUT_VALIDATION_FAIL")
        for error in errors:
            print(f"- {error}")
        return 1

    print("GRAPH_PRIOR_OUTPUT_VALIDATION_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
