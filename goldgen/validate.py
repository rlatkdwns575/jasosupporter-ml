"""Load prompts and validate step JSON."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

PROMPTS_DIR = Path(__file__).parent / "prompts"

_HANGUL = re.compile(r"[\uAC00-\uD7A3]")
_CJK = re.compile(r"[\u4E00-\u9FFF]")
_KANA = re.compile(r"[\u3040-\u30FF]")


def korean_language_violations(text: str, *, label: str = "text") -> list[str]:
    """Reject Chinese/Japanese body text. Tech tokens (ASCII) alone are fine."""
    if not text or not str(text).strip():
        return []
    s = str(text)
    hangul = len(_HANGUL.findall(s))
    cjk = len(_CJK.findall(s))
    kana = len(_KANA.findall(s))
    issues: list[str] = []
    if kana >= 3:
        issues.append(f"{label}: 일본어(가나) 포함 — 한국어만 허용")
    if cjk >= 8 and cjk > hangul:
        issues.append(f"{label}: 중국어/한자 문장 포함 — 한국어만 허용")
    elif hangul == 0 and cjk >= 4:
        issues.append(f"{label}: 한글 없이 한자만 있음 — 한국어만 허용")
    return issues


def collect_string_values(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, list):
        out: list[str] = []
        for item in obj:
            out.extend(collect_string_values(item))
        return out
    if isinstance(obj, dict):
        out = []
        for value in obj.values():
            out.extend(collect_string_values(value))
        return out
    return []

PERSONA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "persona_id",
        "target_job",
        "industry",
        "career_stage",
        "education_level",
        "strength_axes",
        "constraint",
        "experience_budget",
    ],
    "properties": {
        "persona_id": {"type": "string"},
        "target_job": {"type": "string"},
        "industry": {"type": "string"},
        "career_stage": {"type": "string"},
        "education_level": {"type": "string"},
        "strength_axes": {"type": "array", "minItems": 1, "items": {"type": "string"}},
        "constraint": {"type": "string", "enum": ["rich", "partial", "none"]},
        "experience_budget": {"type": "integer"},
        "notes": {"type": "string"},
    },
}

INSIGHT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["allowed_insights", "forbidden_claims"],
    "properties": {
        "allowed_insights": {"type": "array", "minItems": 1, "items": {"type": "string"}},
        "forbidden_claims": {"type": "array", "items": {"type": "string"}},
    },
}

QUESTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["question_types"],
    "properties": {
        "question_types": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "string",
                "enum": ["직무역량", "성장", "도전", "협업", "실행", "지원동기"],
            },
        }
    },
}

ESSAY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["essay"],
    "properties": {"essay": {"type": "string", "minLength": 40}},
}

CRITIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["insight_quality", "question_relevance"],
    "properties": {
        "insight_quality": {"type": "number", "minimum": 0, "maximum": 100},
        "question_relevance": {"type": "number", "minimum": 0, "maximum": 100},
        "issues": {"type": "array", "items": {"type": "string"}},
    },
}


def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")


def validate_json(instance: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    validator = Draft202012Validator(schema)
    return [e.message for e in validator.iter_errors(instance)]


def experience_style_violations(experience: dict[str, Any]) -> list[str]:
    """Step 3 heuristic: no essay voice in facts."""
    facts = experience.get("facts") or {}
    chunks: list[str] = []
    for key in ("project", "context"):
        chunks.append(str(facts.get(key, "")))
    for key in ("roles", "problems", "actions", "results"):
        chunks.extend(str(x) for x in facts.get(key) or [])
    for ev in experience.get("evidence") or []:
        if isinstance(ev, dict):
            chunks.append(str(ev.get("name") or ""))
            chunks.append(str(ev.get("unit") or ""))
    text = "\n".join(chunks)
    issues = []
    if "생각합니다" in text or "저는 " in text:
        issues.append("자소서 문체(저는/생각합니다)가 facts에 있음")
    if "[" in text and "]" in text:
        issues.append("소제목 형태가 facts에 있음")
    required = ("project", "context", "roles", "problems", "actions", "results")
    for key in required:
        val = facts.get(key)
        if val is None or val == "" or val == []:
            issues.append(f"facts.{key} 공란")
    issues.extend(korean_language_violations(text, label="facts"))
    return issues


def insight_language_violations(payload: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    for i, line in enumerate(payload.get("allowed_insights") or []):
        issues.extend(korean_language_violations(str(line), label=f"allowed_insights[{i}]"))
    for i, line in enumerate(payload.get("forbidden_claims") or []):
        issues.extend(korean_language_violations(str(line), label=f"forbidden_claims[{i}]"))
    return issues


def essay_language_violations(essay: str) -> list[str]:
    return korean_language_violations(essay, label="essay")


def evidence_constraint_violations(experience: dict[str, Any], constraint: str) -> list[str]:
    if constraint != "none":
        return []
    issues = []
    for ev in experience.get("evidence") or []:
        if ev.get("type") in ("metric", "award") or ev.get("value") not in (None, "", []):
            if ev.get("type") in ("period", "team"):
                continue
            issues.append("constraint=none 인데 metric/award evidence가 있음")
            break
    return issues
