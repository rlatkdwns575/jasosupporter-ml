"""Evidence Usage 평가.

Experience의 핵심 근거(수치, 수상, 결과)가 응답에 활용되었는지 확인한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class EvidenceEvalResult:
    score: float  # 0~100
    total_evidence: int
    used_evidence: int
    missed: list[str]


def evaluate_evidence(experience: dict[str, Any], response: str) -> EvidenceEvalResult:
    """응답의 Evidence 활용도를 평가한다."""
    evidence_items = experience.get("evidence", [])
    if not evidence_items:
        return EvidenceEvalResult(score=100.0, total_evidence=0, used_evidence=0, missed=[])

    missed = []
    used = 0
    for ev in evidence_items:
        name = str(ev.get("name", ""))
        value = str(ev.get("value", ""))
        found = False
        if name and name in response:
            found = True
        if value and value in response:
            found = True
        if found:
            used += 1
        else:
            missed.append(f"{ev.get('type', '')}: {name}")

    total = len(evidence_items)
    score = (used / total) * 100 if total > 0 else 100.0

    return EvidenceEvalResult(
        score=score,
        total_evidence=total,
        used_evidence=used,
        missed=missed,
    )
