"""SFT 데이터 로딩·검증 유틸리티."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_sft_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """JSONL 파일에서 SFT 행을 로드한다."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Warning: line {i} JSON parse error: {e}")
                continue
            rows.append(row)
    return rows


def validate_sft_row(row: dict[str, Any]) -> list[str]:
    """SFT 행의 기본 유효성을 검사한다. 오류 메시지 리스트 반환."""
    errors = []
    if "experience_id" not in row:
        errors.append("missing experience_id")
    if "question_type" not in row:
        errors.append("missing question_type")
    messages = row.get("messages", [])
    if len(messages) != 3:
        errors.append(f"expected 3 messages, got {len(messages)}")
    else:
        roles = [m.get("role") for m in messages]
        if roles != ["system", "user", "assistant"]:
            errors.append(f"unexpected roles: {roles}")
        for m in messages:
            if not m.get("content", "").strip():
                errors.append(f"empty content for role={m.get('role')}")
    return errors


def filter_by_quality(rows: list[dict[str, Any]], min_score: float = 85.0) -> list[dict[str, Any]]:
    """quality_score가 min_score 이상인 행만 반환한다. score 없으면 포함."""
    return [r for r in rows if r.get("quality_score", min_score) >= min_score]
