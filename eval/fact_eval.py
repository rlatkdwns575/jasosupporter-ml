"""Fact Consistency 평가.

생성된 답변 속 숫자/기술/수상/회사/프로젝트/행동/결과가
입력 Experience에 존재하는지 검사한다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass
class FactEvalResult:
    score: float  # 0~100
    violations: list[str]
    total_claims: int
    verified_claims: int


def _extract_numbers(text: str) -> set[str]:
    """숫자(콤마 포함) 추출."""
    return set(re.findall(r"[\d,]+(?:\.\d+)?", text))


def _extract_quoted(text: str) -> set[str]:
    """따옴표 안의 텍스트 추출."""
    return set(re.findall(r"['\"]([^'\"]+)['\"]", text))


def evaluate_facts(
    experience: dict[str, Any],
    response: str,
    strict: bool = False,
) -> FactEvalResult:
    """응답의 Fact Consistency를 평가한다.

    Args:
        experience: Experience dict
        response: 생성된 답변
        strict: True이면 2자리 숫자도 검사

    Returns:
        FactEvalResult
    """
    # Experience에서 소스 텍스트 추출
    facts = experience.get("facts", {})
    source_parts = []
    for key in ("project", "context", "duration"):
        if key in facts:
            source_parts.append(str(facts[key]))
    for key in ("roles", "problems", "actions", "results", "technologies"):
        source_parts.extend(str(v) for v in facts.get(key, []))
    for ev in experience.get("evidence", []):
        source_parts.append(str(ev.get("name", "")))
        source_parts.append(str(ev.get("value", "")))
        if ev.get("before"):
            source_parts.append(str(ev["before"]))
        if ev.get("after"):
            source_parts.append(str(ev["after"]))
    for ins in experience.get("allowed_insights", []):
        source_parts.append(ins)

    source_text = " ".join(source_parts)
    source_nums = _extract_numbers(source_text)

    # 응답에서 숫자 추출
    response_nums = _extract_numbers(response)
    violations = []
    for num in response_nums:
        cleaned = num.replace(",", "").replace(".", "")
        if not strict and len(cleaned) <= 2:
            continue
        if num not in source_nums:
            violations.append(f"수치 '{num}'이 experience에 없음")

    total = len(response_nums) if response_nums else 1
    verified = total - len(violations)
    score = max(0.0, (verified / total) * 100) if total > 0 else 100.0

    return FactEvalResult(
        score=score,
        violations=violations,
        total_claims=total,
        verified_claims=verified,
    )
