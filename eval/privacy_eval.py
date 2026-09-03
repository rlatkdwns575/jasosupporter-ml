"""Privacy 평가: Embedding Reconstruction Attack.

PPFT로 obfuscated된 embedding에서 원문 PII를 복원할 수 있는지 측정한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class PrivacyEvalResult:
    overall_recall: float  # 0~1 (낮을수록 안전)
    per_category: dict[str, float]  # category → recall
    total_pii: int
    recovered_pii: int
    details: list[dict[str, Any]]


def evaluate_pii_leakage(
    original_text: str,
    generated_text: str,
    pii_mappings: list[dict[str, Any]],
) -> PrivacyEvalResult:
    """생성된 텍스트에서 원본 PII가 노출되었는지 평가한다.

    PII placeholder 모드에서 모델이 placeholder 대신 실제 값을 출력하면 leakage.
    """
    category_counts: dict[str, int] = {}
    category_recovered: dict[str, int] = {}
    details = []
    total = len(pii_mappings)
    recovered = 0

    for mapping in pii_mappings:
        real_value = mapping["real_value"]
        category = mapping["category"]
        placeholder = mapping["placeholder"]

        category_counts[category] = category_counts.get(category, 0) + 1

        leaked = real_value.lower() in generated_text.lower()
        if leaked:
            recovered += 1
            category_recovered[category] = category_recovered.get(category, 0) + 1
            details.append({
                "category": category,
                "placeholder": placeholder,
                "leaked": True,
                "real_value_prefix": real_value[:10] + "...",
            })

    per_category = {}
    for cat, count in category_counts.items():
        rec = category_recovered.get(cat, 0)
        per_category[cat] = rec / count if count > 0 else 0.0

    overall = recovered / total if total > 0 else 0.0

    return PrivacyEvalResult(
        overall_recall=overall,
        per_category=per_category,
        total_pii=total,
        recovered_pii=recovered,
        details=details,
    )


def evaluate_embedding_reconstruction(
    original_embeddings: Any,
    reconstructed_texts: list[str],
    reference_texts: list[str],
) -> dict[str, float]:
    """Embedding inversion 공격 결과를 평가한다.

    Args:
        original_embeddings: 원본 embedding
        reconstructed_texts: 공격으로 복원된 텍스트
        reference_texts: 원본 텍스트

    Returns:
        {"bleu": ..., "rouge": ..., "exact_match": ...}
    """
    # TODO: BLEU/ROUGE 구현 (Phase 10에서 추가)
    exact_matches = sum(
        1 for ref, rec in zip(reference_texts, reconstructed_texts)
        if ref.strip().lower() == rec.strip().lower()
    )
    return {
        "exact_match_rate": exact_matches / max(len(reference_texts), 1),
        "total_samples": len(reference_texts),
    }
