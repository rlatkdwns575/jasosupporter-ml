"""Structure Compliance 평가.

두괄식 구조 5단계:
  ① 요약 ② 소제목 ③ 인사이트 ④ 경험 설명 ⑤ 구체적 과정
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StructureEvalResult:
    score: float  # 0~100
    issues: list[str]
    has_summary: bool
    has_heading: bool
    paragraph_count: int


def evaluate_structure(response: str) -> StructureEvalResult:
    """두괄식 구조 준수 여부를 평가한다."""
    paragraphs = [p.strip() for p in response.split("\n\n") if p.strip()]
    issues = []

    # ① 첫 문단이 짧은 요약인가
    has_summary = False
    if paragraphs:
        first = paragraphs[0]
        if len(first) <= 200:
            has_summary = True
        else:
            issues.append("첫 문단이 200자 초과 (두괄식 요약이 아닐 수 있음)")

    # ② 소제목 존재 ([...] 형태)
    has_heading = any("[" in p and "]" in p for p in paragraphs)
    if not has_heading:
        # | 구분자 형태도 허용
        has_heading = any("|" in p for p in paragraphs[:3])
    if not has_heading:
        issues.append("소제목(경험명) 없음")

    # 문단 수
    if len(paragraphs) < 3:
        issues.append(f"문단 수 부족 ({len(paragraphs)}개, 최소 3개)")
    if len(paragraphs) < 2:
        issues.append("내용이 너무 짧음")

    score = max(0, 100 - len(issues) * 20)

    return StructureEvalResult(
        score=score,
        issues=issues,
        has_summary=has_summary,
        has_heading=has_heading,
        paragraph_count=len(paragraphs),
    )
