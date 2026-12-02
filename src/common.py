"""Shared constants and helpers. Do not run this file directly."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# area code -> (area name used in the "area" field, {type code: type name used in the "type" field})
AREAS = {
    "RSN": ("reasoning", {
        "DED": "deductive", "IND": "inductive", "ABD": "abductive", "ANA": "analogical",
        "CAU": "causal", "CTF": "counterfactual", "COM": "commonsense"}),
    "ANL": ("analysis", {
        "DSC": "descriptive", "DGN": "diagnostic", "PRD": "predictive", "PSC": "prescriptive",
        "CMP": "comparative", "CRT": "critical", "EXP": "exploratory"}),
    "QA": ("qa", {
        "FAC": "factual", "CON": "conceptual", "PRO": "procedural", "APP": "application",
        "CLR": "clarification", "FLS": "false-premise", "MHP": "multi-hop"}),
    "MEM": ("memory", {
        "REC": "short-term recall", "WRK": "working memory", "FUP": "follow-up reference",
        "UPD": "instruction update", "LNG": "long-context distraction",
        "SUM": "summarization", "ISO": "session isolation"}),
    "MM": ("multimodal", {
        "COD": "code screenshot", "DIA": "diagram", "EQU": "equation", "TAB": "table or chart",
        "HND": "handwritten or low quality", "CRP": "insufficient or cropped", "MIX": "image plus text"}),
}
AREA_NAME_TO_CODE = {v[0]: k for k, v in AREAS.items()}
COURSES = ["os", "dsa", "db", "net", "test", "math", "pl"]
KINDS = ["core", "edge", "adversarial"]
VALIDATORS = ["judge", "exact", "numeric", "code_tests"]
REQUIRED_KEYS = ["id", "area", "type", "course", "kind", "turns", "files",
                 "reference", "rubric", "validator"]


def load_json_array(path):
    """Load a JSON array from a file. Tolerates ``` fences around the JSON."""
    text = Path(path).read_text(encoding="utf-8").strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    data = json.loads(text)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise ValueError("file must contain a JSON array of cases")
    return data


def load_cases(path):
    return load_json_array(path)


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def resolve(path):
    """Resolve a path given on the command line (absolute, cwd-relative or repo-relative)."""
    p = Path(path)
    if p.exists():
        return p
    q = ROOT / path
    return q if q.exists() else p
