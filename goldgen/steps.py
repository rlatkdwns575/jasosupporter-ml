"""Single-step LLM calls with schema checks."""

from __future__ import annotations

import json
import re
from typing import Any

from goldgen.ollama_client import OllamaClient, OllamaError
from goldgen.slots import PersonaSlot, category_label
from goldgen.validate import (
    CRITIC_SCHEMA,
    ESSAY_SCHEMA,
    INSIGHT_SCHEMA,
    PERSONA_SCHEMA,
    QUESTION_SCHEMA,
    essay_language_violations,
    evidence_constraint_violations,
    experience_style_violations,
    insight_language_violations,
    korean_language_violations,
    load_prompt,
    validate_json,
)
from preprocessing.dataset_builder import MASTER_QUESTION_TYPES


class StepError(RuntimeError):
    pass


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return [str(value)]


EVIDENCE_TYPE_ALIASES = {
    "team_size": "team",
    "teamsize": "team",
    "members": "team",
    "technology": "tech",
    "technologies": "tech",
    "tech_stack": "tech",
    "stack": "tech",
    "duration": "period",
    "time": "period",
    "period_time": "period",
    "date": "period",
    "result": "outcome",
    "results": "outcome",
    "achievement": "outcome",
    "kpi": "metric",
    "score": "metric",
    "prize": "award",
    "award_name": "award",
}
ALLOWED_EVIDENCE_TYPES = frozenset({"metric", "award", "tech", "outcome", "period", "team"})


def normalize_experience_payload(data: dict[str, Any], experience_id: str) -> dict[str, Any]:
    facts = data.get("facts")
    if not isinstance(facts, dict):
        facts = {}
        for key in (
            "project",
            "context",
            "roles",
            "problems",
            "actions",
            "results",
            "technologies",
            "duration",
            "team_size",
        ):
            if key in data:
                facts[key] = data[key]
    for key in ("roles", "problems", "actions", "results", "technologies"):
        facts[key] = _as_str_list(facts.get(key))
    for key in ("project", "context", "duration"):
        if key in facts and facts[key] is not None and not isinstance(facts[key], str):
            facts[key] = str(facts[key])
    if "team_size" in facts and not isinstance(facts["team_size"], int):
        try:
            facts["team_size"] = int(facts["team_size"])
        except (TypeError, ValueError):
            facts.pop("team_size", None)
    evidence = data.get("evidence")
    if not isinstance(evidence, list):
        evidence = []
    clean_ev = []
    for ev in evidence:
        if not isinstance(ev, dict) or "name" not in ev:
            continue
        raw_type = str(ev.get("type") or "").strip().lower()
        ev_type = EVIDENCE_TYPE_ALIASES.get(raw_type, raw_type)
        if ev_type not in ALLOWED_EVIDENCE_TYPES:
            continue
        item = dict(ev)
        item["type"] = ev_type
        clean_ev.append(item)
    return {
        "experience_id": experience_id,
        "facts": facts,
        "evidence": clean_ev,
    }


def _join_essay_parts(parts: list[str]) -> str:
    return "\n\n".join(p.strip() for p in parts if str(p).strip())


def _dict_looks_like_essay_parts(payload: dict[str, Any]) -> bool:
    if any(k in payload for k in ("facts", "experience_id", "project", "roles", "allowed_insights")):
        return False
    if not payload:
        return False
    return all(
        isinstance(v, (str, int, float))
        or (isinstance(v, list) and all(isinstance(x, str) for x in v))
        for v in payload.values()
    )


def normalize_essay_payload(data: dict[str, Any]) -> dict[str, Any]:
    """qwen3:1.7b often returns 5단 as a list or object instead of one string."""
    essay = data.get("essay") if isinstance(data, dict) else None
    if essay is None and isinstance(data, dict) and _dict_looks_like_essay_parts(data):
        essay = data
    if isinstance(essay, list):
        essay = _join_essay_parts([str(x) for x in essay])
    elif isinstance(essay, dict) and _dict_looks_like_essay_parts(essay):
        def _key_order(key: Any) -> tuple[int, str]:
            match = re.match(r"(\d+)", str(key).strip())
            return (int(match.group(1)) if match else 99, str(key))

        values: list[str] = []
        for key in sorted(essay.keys(), key=_key_order):
            value = essay[key]
            if isinstance(value, str) and value.strip():
                values.append(value.strip())
            elif isinstance(value, list):
                values.append(_join_essay_parts([str(x) for x in value]))
        essay = _join_essay_parts(values)
    if isinstance(essay, str) and essay.strip():
        return {"essay": essay.strip()}
    return data if isinstance(data, dict) else {"essay": str(data)}


def repair_essay_structure(essay: str, experience: dict[str, Any]) -> str:
    """Small models drop [소제목]. Insert facts.project; drop dumped JSON blobs."""
    paragraphs = [p.strip() for p in essay.split("\n\n") if p.strip()]
    cleaned: list[str] = []
    for para in paragraphs:
        head = para[:120]
        if (para.startswith("{") or para.startswith("['") or para.startswith("{\"")) and (
            "project" in head or "roles" in head or "facts" in head
        ):
            continue
        cleaned.append(para)
    paragraphs = cleaned or [p.strip() for p in essay.split("\n\n") if p.strip()]
    project = str((experience.get("facts") or {}).get("project") or "").strip()
    has_heading = any("[" in p and "]" in p for p in paragraphs) or any(
        "|" in p for p in paragraphs[:3]
    )
    if not has_heading and project:
        heading = f"[{project}]"
        paragraphs = [paragraphs[0], heading, *paragraphs[1:]] if paragraphs else [heading]
    return "\n\n".join(paragraphs)


def normalize_insight_payload(data: dict[str, Any]) -> dict[str, Any]:
    if isinstance(data.get("allowed_insights"), (list, str)):
        data["allowed_insights"] = _as_str_list(data.get("allowed_insights"))
        data["forbidden_claims"] = _as_str_list(data.get("forbidden_claims"))
        return data
    for value in data.values():
        if isinstance(value, dict) and "allowed_insights" in value:
            return normalize_insight_payload(value)
    return data


def _require(client: OllamaClient, model: str, prompt_name: str, user: str, schema: dict) -> dict[str, Any]:
    system = load_prompt(prompt_name)
    try:
        data = client.chat_json(model, system, user)
    except OllamaError as exc:
        raise StepError(str(exc)) from exc
    errors = validate_json(data, schema)
    if errors:
        raise StepError(f"{prompt_name} schema: {errors[:3]}")
    return data


def generate_persona(
    client: OllamaClient,
    model: str,
    persona_id: str,
    slot: PersonaSlot,
) -> dict[str, Any]:
    user = (
        f"persona_id={persona_id}\n"
        f"target_job={slot.target_job}\n"
        f"industry={slot.industry}\n"
        f"career_stage={slot.career_stage}\n"
        f"constraint={slot.constraint}\n"
        f"experience_budget={slot.experience_budget}\n"
        "education_level은 구체 학교명 없이 학력 밴드만."
    )
    data = client.chat_json(model, load_prompt("persona"), user)
    data["persona_id"] = persona_id
    data["target_job"] = slot.target_job
    data["industry"] = slot.industry
    data["career_stage"] = slot.career_stage
    data["constraint"] = slot.constraint
    data["experience_budget"] = int(slot.experience_budget)
    if not isinstance(data.get("strength_axes"), list):
        data["strength_axes"] = [str(data.get("strength_axes") or "실행력")]
    if not str(data.get("education_level") or "").strip():
        data["education_level"] = "대학교 재학/졸업(학교명 비공개)"
    errors = validate_json(data, PERSONA_SCHEMA)
    if errors:
        raise StepError(f"persona schema: {errors[:3]}")
    lang = []
    for field in ("education_level", "notes"):
        lang.extend(korean_language_violations(str(data.get(field) or ""), label=field))
    for axis in data.get("strength_axes") or []:
        lang.extend(korean_language_violations(str(axis), label="strength_axes"))
    if lang:
        raise StepError("; ".join(lang[:3]))
    return data


def generate_experience(
    client: OllamaClient,
    model: str,
    experience_id: str,
    persona: dict[str, Any],
    category: str,
    constraint: str,
) -> dict[str, Any]:
    user = json.dumps(
        {
            "experience_id": experience_id,
            "persona": {
                "target_job": persona.get("target_job"),
                "career_stage": persona.get("career_stage"),
                "constraint": constraint,
            },
            "category": category,
            "category_hint": category_label(category),
        },
        ensure_ascii=False,
    )
    last_error = ""
    for _attempt in range(2):
        data = _require(client, model, "experience", user, {"type": "object"})
        nested = data.get("facts")
        if isinstance(nested, dict) and isinstance(nested.get("facts"), dict):
            data = nested
        data = normalize_experience_payload(data, experience_id)
        style = experience_style_violations(data)
        constraint_issues = evidence_constraint_violations(data, constraint)
        if not style and not constraint_issues:
            return data
        last_error = "; ".join(style + constraint_issues)
    raise StepError(last_error)


def generate_insights(
    client: OllamaClient,
    model: str,
    experience: dict[str, Any],
) -> dict[str, Any]:
    user = json.dumps({"experience": experience}, ensure_ascii=False)
    last_error = ""
    for _attempt in range(2):
        try:
            raw = client.chat_json(model, load_prompt("insight"), user)
        except OllamaError as exc:
            raise StepError(str(exc)) from exc
        extra = normalize_insight_payload(raw if isinstance(raw, dict) else {})
        errors = validate_json(extra, INSIGHT_SCHEMA)
        if errors:
            last_error = f"insight schema: {errors[:3]}"
            continue
        lang = insight_language_violations(extra)
        if lang:
            last_error = "; ".join(lang[:3])
            continue
        return extra
    raise StepError(last_error or "insight language/schema failed")


def select_questions(
    client: OllamaClient,
    model: str,
    experience: dict[str, Any],
    *,
    enable_q6: bool,
    limit: int,
) -> list[str]:
    allowed = [q for q in MASTER_QUESTION_TYPES if enable_q6 or q != "지원동기"]
    user = json.dumps(
        {
            "experience": {
                "facts": experience.get("facts"),
                "evidence": experience.get("evidence"),
            },
            "allowed": allowed,
            "limit": limit,
        },
        ensure_ascii=False,
    )
    try:
        data = _require(client, model, "question", user, QUESTION_SCHEMA)
        types = [t for t in data["question_types"] if t in allowed]
    except StepError:
        types = _heuristic_questions(experience, allowed)
    if not types:
        types = _heuristic_questions(experience, allowed)
    # unique, preserve order, cap
    seen: list[str] = []
    for t in types:
        if t not in seen:
            seen.append(t)
    return seen[:limit]


def _heuristic_questions(experience: dict[str, Any], allowed: list[str]) -> list[str]:
    blob = json.dumps(experience.get("facts") or {}, ensure_ascii=False)
    picked: list[str] = []
    mapping = [
        ("협업", ("팀", "갈등", "조율", "의견")),
        ("실행", ("개선", "도입", "자동화", "아이디어")),
        ("도전", ("목표", "도전", "끝까지")),
        ("성장", ("배웠", "보완", "강점")),
        ("직무역량", ("직무", "준비", "프로젝트", "인턴")),
    ]
    for qtype, keys in mapping:
        if qtype in allowed and any(k in blob for k in keys):
            picked.append(qtype)
    if not picked and allowed:
        picked = allowed[:2]
    return picked


def generate_essay(
    client: OllamaClient,
    model: str,
    experience: dict[str, Any],
    question_type: str,
    question_text: str,
    job_title: str,
) -> str:
    user = json.dumps(
        {
            "question_type": question_type,
            "question": question_text,
            "target_job": job_title,
            "experience": experience,
        },
        ensure_ascii=False,
    )
    last_error = ""
    for _attempt in range(2):
        data = client.chat_json(model, load_prompt("essay"), user)
        data = normalize_essay_payload(data if isinstance(data, dict) else {"essay": data})
        errors = validate_json(data, ESSAY_SCHEMA)
        if errors:
            last_error = f"essay schema: {errors[:3]}"
            continue
        essay = repair_essay_structure(str(data["essay"]).strip(), experience)
        lang = essay_language_violations(essay)
        if lang:
            last_error = "; ".join(lang[:3])
            continue
        return essay
    raise StepError(last_error or "essay language/schema failed")


def rewrite_essay(
    client: OllamaClient,
    model: str,
    experience: dict[str, Any],
    question_type: str,
    essay: str,
    issues: list[str],
) -> str:
    user = json.dumps(
        {
            "question_type": question_type,
            "issues": issues,
            "essay": essay,
            "experience": experience,
        },
        ensure_ascii=False,
    )
    data = client.chat_json(model, load_prompt("rewrite"), user)
    data = normalize_essay_payload(data if isinstance(data, dict) else {"essay": data})
    errors = validate_json(data, ESSAY_SCHEMA)
    if errors:
        raise StepError(f"rewrite schema: {errors[:3]}")
    essay = repair_essay_structure(str(data["essay"]).strip(), experience)
    lang = essay_language_violations(essay)
    if lang:
        raise StepError("; ".join(lang[:3]))
    return essay


def critic_scores(
    client: OllamaClient,
    model: str,
    experience: dict[str, Any],
    question_type: str,
    essay: str,
) -> dict[str, Any]:
    user = json.dumps(
        {
            "question_type": question_type,
            "essay": essay,
            "allowed_insights": experience.get("allowed_insights"),
            "facts": experience.get("facts"),
        },
        ensure_ascii=False,
    )
    return _require(client, model, "critic", user, CRITIC_SCHEMA)
