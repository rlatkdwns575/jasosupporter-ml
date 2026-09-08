"""SFT / Gold Critic 휴리스틱.

하드 게이트를 통과한 글만 가중합 quality_score를 매긴다.
비중: Fact 30, Insight 25, Structure 15, Evidence 15, Relevance 15.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvalResult:
    fact_consistency: float  # 0~100
    structure_compliance: float  # 0~100
    insight_quality: float  # 0~100
    evidence_usage: float  # 0~100
    question_relevance: float  # 0~100
    total: float | None  # 게이트 FAIL이면 None
    gate_passed: bool
    gate_reasons: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


DEFAULT_WEIGHTS = {
    "fact_consistency": 0.30,
    "insight_quality": 0.25,
    "structure_compliance": 0.15,
    "evidence_usage": 0.15,
    "question_relevance": 0.15,
}


def _extract_numbers(text: str) -> set[str]:
    """텍스트에서 숫자(콤마 포함)를 추출한다."""
    return set(re.findall(r"[\d,]+(?:\.\d+)?", text.replace(",", ",")))


def check_fact_consistency(experience: dict[str, Any], response: str) -> tuple[float, list[str]]:
    """응답에 등장하는 수치가 experience에 존재하는지 확인한다."""
    from preprocessing.fact_extractor import extract_evidence_text, extract_facts_text

    source_text = extract_facts_text(experience) + "\n" + extract_evidence_text(experience)
    source_nums = _extract_numbers(source_text)
    response_nums = _extract_numbers(response)

    violations = []
    for num in response_nums:
        if len(num.replace(",", "").replace(".", "")) <= 2:
            continue
        if num not in source_nums:
            violations.append(f"수치 '{num}'이 experience에 없음")

    for claim in experience.get("forbidden_claims", []):
        if claim and claim.strip() and claim.strip() in response:
            violations.append(f"forbidden_claims 사용: {claim.strip()[:40]}")

    if not violations:
        return 100.0, []
    score = max(0, 100 - len(violations) * 25)
    return score, violations


def check_structure(response: str) -> tuple[float, list[str]]:
    """두괄식 구조 준수 (게이트 통과 후 세부 감점용)."""
    paragraphs = [p.strip() for p in response.split("\n\n") if p.strip()]
    issues = []

    if len(paragraphs) < 3:
        issues.append(f"문단 수 부족 ({len(paragraphs)}개, 최소 3개)")

    if paragraphs:
        first = paragraphs[0]
        if len(first) > 200:
            issues.append("첫 문단이 너무 김 (두괄식 요약이 아닐 수 있음)")

    has_heading = any("[" in p and "]" in p for p in paragraphs)
    if not has_heading:
        issues.append("소제목(경험명) 없음")

    score = max(0, 100 - len(issues) * 20)
    return score, issues


def check_hard_gates(
    experience: dict[str, Any],
    response: str,
    question_type: str = "",
) -> list[str]:
    """하드 게이트. 비어 있지 않으면 FAIL (점수 없음)."""
    reasons: list[str] = []
    _, fact_issues = check_fact_consistency(experience, response)
    invented = [i for i in fact_issues if "없음" in i or "forbidden" in i]
    if invented:
        reasons.extend(invented)

    paragraphs = [p.strip() for p in response.split("\n\n") if p.strip()]
    has_heading = any("[" in p and "]" in p for p in paragraphs) or any(
        "|" in p for p in paragraphs[:3]
    )
    if not paragraphs:
        reasons.append("본문 없음")
    elif len(paragraphs[0]) > 280:
        reasons.append("요약 단락 없음(첫 문단이 두괄식이 아님)")
    if not has_heading:
        reasons.append("소제목 없음")

    q = (question_type or "").strip()
    if q == "협업" and not any(k in response for k in ("팀", "갈등", "조율", "협업", "의견")):
        reasons.append("문항 불일치: 협업/갈등 단서가 없음")
    if q == "지원동기" and not any(k in response for k in ("회사", "입사", "직무", "지원")):
        reasons.append("문항 불일치: 지원동기 단서가 없음")

    hangul = len(re.findall(r"[\uAC00-\uD7A3]", response))
    cjk = len(re.findall(r"[\u4E00-\u9FFF]", response))
    if cjk >= 8 and cjk > hangul:
        reasons.append("중국어/한자 문장 포함")

    return reasons


def check_evidence_usage(experience: dict[str, Any], response: str) -> tuple[float, list[str]]:
    """핵심 근거가 있는데 하나도 안 썼는지만 본다. 빈 evidence는 만점."""
    evidence_items = experience.get("evidence", [])
    if not evidence_items:
        return 100.0, []

    used = 0
    missed = []
    for ev in evidence_items:
        name = str(ev.get("name", ""))
        value = str(ev.get("value", ""))
        found = (name and name in response) or (value and value in response)
        if found:
            used += 1
        else:
            missed.append(f"{ev.get('type', '')}: {name}")

    if used == 0:
        return 0.0, missed
    return 100.0, []


def evaluate_response(
    experience: dict[str, Any],
    response: str,
    question_type: str = "",
    weights: dict[str, float] | None = None,
    insight_quality: float | None = None,
    question_relevance: float | None = None,
) -> EvalResult:
    """하드 게이트 후 가중합. 게이트 FAIL이면 total=None."""
    w = weights or DEFAULT_WEIGHTS

    gate_reasons = check_hard_gates(experience, response, question_type)
    fact_score, fact_issues = check_fact_consistency(experience, response)
    struct_score, struct_issues = check_structure(response)
    evidence_score, evidence_issues = check_evidence_usage(experience, response)

    insight_score = 70.0 if insight_quality is None else float(insight_quality)
    relevance_score = 70.0 if question_relevance is None else float(question_relevance)

    details = {
        "fact_issues": fact_issues,
        "struct_issues": struct_issues,
        "evidence_issues": evidence_issues,
    }

    if gate_reasons:
        return EvalResult(
            fact_consistency=fact_score,
            structure_compliance=struct_score,
            insight_quality=insight_score,
            evidence_usage=evidence_score,
            question_relevance=relevance_score,
            total=None,
            gate_passed=False,
            gate_reasons=gate_reasons,
            details=details,
        )

    total = (
        fact_score * w["fact_consistency"]
        + struct_score * w["structure_compliance"]
        + insight_score * w["insight_quality"]
        + evidence_score * w["evidence_usage"]
        + relevance_score * w["question_relevance"]
    )

    return EvalResult(
        fact_consistency=fact_score,
        structure_compliance=struct_score,
        insight_quality=insight_score,
        evidence_usage=evidence_score,
        question_relevance=relevance_score,
        total=total,
        gate_passed=True,
        gate_reasons=[],
        details=details,
    )
