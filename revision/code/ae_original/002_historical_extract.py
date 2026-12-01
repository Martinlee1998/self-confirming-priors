import re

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
