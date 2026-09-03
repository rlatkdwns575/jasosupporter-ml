"""Experience JSON에서 facts/evidence/insights를 텍스트로 추출한다.

SFT user 프롬프트에 주입할 Experience 카드 텍스트를 생성하는 역할.
"""

from __future__ import annotations

from typing import Any


def extract_facts_text(experience: dict[str, Any]) -> str:
    """Experience dict → 사실 요약 텍스트 (SFT user 메시지에 삽입)."""
    facts = experience.get("facts", {})
    lines: list[str] = []

    if facts.get("project"):
        lines.append(f"프로젝트: {facts['project']}")
    if facts.get("context"):
        lines.append(f"배경: {facts['context']}")
    if facts.get("duration"):
        lines.append(f"기간: {facts['duration']}")
    if facts.get("team_size"):
        lines.append(f"팀 인원: {facts['team_size']}명")
    for role in facts.get("roles", []):
        lines.append(f"역할: {role}")
    for problem in facts.get("problems", []):
        lines.append(f"문제: {problem}")
    for action in facts.get("actions", []):
        lines.append(f"행동: {action}")
    for result in facts.get("results", []):
        lines.append(f"결과: {result}")
    for tech in facts.get("technologies", []):
        lines.append(f"기술: {tech}")

    return "\n".join(lines)


def extract_evidence_text(experience: dict[str, Any]) -> str:
    """Evidence 배열 → 근거 텍스트."""
    lines: list[str] = []
    for ev in experience.get("evidence", []):
        name = ev.get("name", "")
        value = ev.get("value", "")
        unit = ev.get("unit", "")
        before = ev.get("before")
        after = ev.get("after")
        if before is not None and after is not None:
            lines.append(f"[{ev.get('type', '')}] {name}: {before} → {after} {unit}".strip())
        elif value:
            lines.append(f"[{ev.get('type', '')}] {name}: {value}{unit}")
        else:
            lines.append(f"[{ev.get('type', '')}] {name}")
    return "\n".join(lines)


def extract_insights_text(experience: dict[str, Any]) -> str:
    """allowed_insights → 인사이트 텍스트."""
    insights = experience.get("allowed_insights", [])
    return "\n".join(f"- {i}" for i in insights)


def build_experience_card(experience: dict[str, Any]) -> str:
    """SFT user 메시지에 들어갈 전체 Experience 카드 텍스트."""
    sections = []

    facts = extract_facts_text(experience)
    if facts:
        sections.append(f"[사실]\n{facts}")

    evidence = extract_evidence_text(experience)
    if evidence:
        sections.append(f"[근거]\n{evidence}")

    insights = extract_insights_text(experience)
    if insights:
        sections.append(f"[도출 가능한 인사이트]\n{insights}")

    return "\n\n".join(sections)
