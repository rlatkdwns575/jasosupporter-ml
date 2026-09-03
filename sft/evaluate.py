"""SFT 모델 출력 품질 평가.

Fact Consistency, Structure Compliance, Insight Quality, Evidence Usage를 측정한다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass
class EvalResult:
    fact_consistency: float  # 0~100
    structure_compliance: float  # 0~100
    insight_quality: float  # 0~100
    evidence_usage: float  # 0~100
    question_relevance: float  # 0~100
    total: float  # 가중 합계
    details: dict[str, Any]


# --- Fact Consistency ---

def _extract_numbers(text: str) -> set[str]:
    """텍스트에서 숫자(콤마 포함)를 추출한다."""
    return set(re.findall(r"[\d,]+(?:\.\d+)?", text.replace(",", ",")))


def check_fact_consistency(experience: dict[str, Any], response: str) -> tuple[float, list[str]]:
    """응답에 등장하는 수치가 experience에 존재하는지 확인한다.

    Returns:
        (score 0~100, violations list)
    """
    from preprocessing.fact_extractor import extract_facts_text, extract_evidence_text

    source_text = extract_facts_text(experience) + "\n" + extract_evidence_text(experience)
    source_nums = _extract_numbers(source_text)
    response_nums = _extract_numbers(response)

    violations = []
    for num in response_nums:
        # 1~2자리 숫자는 일반 표현일 수 있으므로 제외
        if len(num.replace(",", "").replace(".", "")) <= 2:
            continue
        if num not in source_nums:
            violations.append(f"수치 '{num}'이 experience에 없음")

    if not response_nums:
        return 100.0, []
    score = max(0, 100 - len(violations) * 25)
    return score, violations


# --- Structure Compliance ---

_STRUCTURE_MARKERS = [
    "요약/핵심 메시지",
    "소제목/경험명",
    "인사이트/깨달음",
    "경험 설명",
    "구체적 과정",
]


def check_structure(response: str) -> tuple[float, list[str]]:
    """두괄식 구조(5단계) 준수 여부를 확인한다.

    간이 휴리스틱: 문단 수와 첫 문단이 요약인지 확인.
    """
    paragraphs = [p.strip() for p in response.split("\n\n") if p.strip()]
    issues = []

    if len(paragraphs) < 3:
        issues.append(f"문단 수 부족 ({len(paragraphs)}개, 최소 3개)")

    # 첫 문단이 짧은 요약인지 (두괄식)
    if paragraphs:
        first = paragraphs[0]
        if len(first) > 200:
            issues.append("첫 문단이 너무 김 (두괄식 요약이 아닐 수 있음)")

    # 소제목 존재 여부 ([ ] 또는 |)
    has_heading = any("[" in p and "]" in p for p in paragraphs)
    if not has_heading:
        issues.append("소제목(경험명) 없음")

    score = max(0, 100 - len(issues) * 20)
    return score, issues


# --- Evidence Usage ---

def check_evidence_usage(experience: dict[str, Any], response: str) -> tuple[float, list[str]]:
    """experience의 핵심 근거가 응답에 활용되었는지 확인한다."""
    evidence_items = experience.get("evidence", [])
    if not evidence_items:
        return 100.0, []

    missed = []
    for ev in evidence_items:
        name = str(ev.get("name", ""))
        value = str(ev.get("value", ""))
        if name and name not in response and value and value not in response:
            missed.append(f"근거 '{name}' 미사용")

    score = max(0, 100 - (len(missed) / len(evidence_items)) * 100)
    return score, missed


# --- Aggregate ---

def evaluate_response(
    experience: dict[str, Any],
    response: str,
    question_type: str = "",
    weights: dict[str, float] | None = None,
) -> EvalResult:
    """응답 품질을 종합 평가한다."""
    w = weights or {
        "fact_consistency": 0.30,
        "structure_compliance": 0.20,
        "insight_quality": 0.20,
        "evidence_usage": 0.15,
        "question_relevance": 0.15,
    }

    fact_score, fact_issues = check_fact_consistency(experience, response)
    struct_score, struct_issues = check_structure(response)
    evidence_score, evidence_issues = check_evidence_usage(experience, response)

    # Insight quality와 question relevance는 LLM judge가 필요하므로 placeholder
    insight_score = 70.0  # TODO: LLM-as-judge
    relevance_score = 70.0  # TODO: LLM-as-judge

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
        details={
            "fact_issues": fact_issues,
            "struct_issues": struct_issues,
            "evidence_issues": evidence_issues,
        },
    )
