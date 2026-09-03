"""A~D 비교 실험 프레임워크.

A. Qwen Base
B. Qwen Base + RAG
C. Qwen QLoRA + RAG
D. Qwen QLoRA + RAG + PPFT

사용:
  python -m eval.experiment_runner --experiments A,C,D
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from eval.evidence_eval import evaluate_evidence
from eval.fact_eval import evaluate_facts
from eval.privacy_eval import PrivacyEvalResult, evaluate_pii_leakage
from eval.structure_eval import evaluate_structure


@dataclass
class ExperimentResult:
    experiment: str
    sample_id: str
    fact_score: float
    structure_score: float
    evidence_score: float
    insight_score: float  # placeholder
    privacy_recall: float  # 낮을수록 안전
    response_length: int


def run_single_evaluation(
    experiment_name: str,
    sample_id: str,
    experience: dict[str, Any],
    response: str,
    pii_mappings: list[dict[str, Any]] | None = None,
) -> ExperimentResult:
    """단일 샘플에 대해 전체 평가를 실행한다."""
    fact = evaluate_facts(experience, response)
    structure = evaluate_structure(response)
    evidence = evaluate_evidence(experience, response)

    privacy_recall = 0.0
    if pii_mappings:
        privacy = evaluate_pii_leakage("", response, pii_mappings)
        privacy_recall = privacy.overall_recall

    return ExperimentResult(
        experiment=experiment_name,
        sample_id=sample_id,
        fact_score=fact.score,
        structure_score=structure.score,
        evidence_score=evidence.score,
        insight_score=70.0,  # TODO: LLM-as-judge
        privacy_recall=privacy_recall,
        response_length=len(response),
    )


def aggregate_results(results: list[ExperimentResult]) -> dict[str, dict[str, float]]:
    """실험별 평균 점수를 계산한다."""
    by_experiment: dict[str, list[ExperimentResult]] = {}
    for r in results:
        by_experiment.setdefault(r.experiment, []).append(r)

    summary = {}
    for exp, items in by_experiment.items():
        n = len(items)
        summary[exp] = {
            "fact_score": sum(i.fact_score for i in items) / n,
            "structure_score": sum(i.structure_score for i in items) / n,
            "evidence_score": sum(i.evidence_score for i in items) / n,
            "insight_score": sum(i.insight_score for i in items) / n,
            "privacy_recall": sum(i.privacy_recall for i in items) / n,
            "avg_length": sum(i.response_length for i in items) / n,
            "n_samples": n,
        }
    return summary


def save_report(
    results: list[ExperimentResult],
    output_path: str | Path,
) -> None:
    """실험 결과를 JSON 파일로 저장한다."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "summary": aggregate_results(results),
        "details": [asdict(r) for r in results],
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Report saved to {output_path}")
