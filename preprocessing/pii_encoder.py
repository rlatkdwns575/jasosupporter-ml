"""PII 탐지 + placeholder 치환.

Level 1: PERSON, PHONE, EMAIL
Level 2: Level 1 + SCHOOL, COMPANY, PROJECT
Level 3: Level 2 + DATE, ADDRESS, ORGANIZATION, ID, ACCOUNT
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# --- Regex patterns ---

_PATTERNS: dict[str, re.Pattern] = {
    "EMAIL": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "PHONE": re.compile(r"\b0\d{1,2}[-.\s]?\d{3,4}[-.\s]?\d{4}\b"),
    "DATE": re.compile(r"\b\d{4}[.\-/]\d{1,2}(?:[.\-/]\d{1,2})?\b"),
}

# Category → PII level
CATEGORY_LEVELS: dict[str, int] = {
    "PERSON": 1,
    "PHONE": 1,
    "EMAIL": 1,
    "SCHOOL": 2,
    "COMPANY": 2,
    "PROJECT": 2,
    "DATE": 3,
    "ADDRESS": 3,
    "ORGANIZATION": 3,
    "ID": 3,
    "ACCOUNT": 3,
}


@dataclass
class PIIMapping:
    placeholder: str
    real_value: str
    category: str
    level: int


@dataclass
class PIIEncoder:
    """텍스트에서 PII를 placeholder로 치환한다."""

    level: int = 2
    mappings: list[PIIMapping] = field(default_factory=list)
    _counters: dict[str, int] = field(default_factory=dict)

    def _next_placeholder(self, category: str) -> str:
        self._counters.setdefault(category, 0)
        self._counters[category] += 1
        return f"<{category}_{self._counters[category]}>"

    def _find_existing(self, real_value: str, category: str) -> str | None:
        for m in self.mappings:
            if m.real_value == real_value and m.category == category:
                return m.placeholder
        return None

    def add_known_pii(self, real_value: str, category: str) -> str:
        """수동으로 PII 항목을 등록하고 placeholder를 반환한다."""
        cat_level = CATEGORY_LEVELS.get(category, 3)
        if cat_level > self.level:
            return real_value
        existing = self._find_existing(real_value, category)
        if existing:
            return existing
        placeholder = self._next_placeholder(category)
        self.mappings.append(PIIMapping(
            placeholder=placeholder,
            real_value=real_value,
            category=category,
            level=cat_level,
        ))
        return placeholder

    def encode_text(self, text: str) -> str:
        """텍스트 내 등록된 PII를 placeholder로 치환한다."""
        result = text
        # 긴 값부터 치환해서 부분 매칭 방지
        sorted_mappings = sorted(self.mappings, key=lambda m: -len(m.real_value))
        for m in sorted_mappings:
            if CATEGORY_LEVELS.get(m.category, 3) <= self.level:
                result = result.replace(m.real_value, m.placeholder)

        # Regex 기반 자동 탐지
        for category, pattern in _PATTERNS.items():
            cat_level = CATEGORY_LEVELS.get(category, 3)
            if cat_level > self.level:
                continue
            for match in pattern.finditer(result):
                val = match.group()
                if val.startswith("<") and val.endswith(">"):
                    continue
                placeholder = self._find_existing(val, category) or self.add_known_pii(val, category)
                result = result.replace(val, placeholder)

        return result

    def decode_text(self, text: str) -> str:
        """Placeholder → 원본 복원."""
        result = text
        for m in self.mappings:
            result = result.replace(m.placeholder, m.real_value)
        return result

    def encode_experience(self, experience: dict[str, Any]) -> dict[str, Any]:
        """Experience dict의 PII 필드에서 매핑을 등록하고, facts 텍스트를 치환한다."""
        # PII 필드에서 매핑 등록
        for pii_item in experience.get("pii", []):
            self.add_known_pii(
                real_value=pii_item["real_value"],
                category=pii_item["category"],
            )

        import copy
        enc = copy.deepcopy(experience)
        facts = enc.get("facts", {})

        # 문자열 필드 치환
        for key in ("project", "context", "duration"):
            if key in facts and isinstance(facts[key], str):
                facts[key] = self.encode_text(facts[key])

        # 리스트 필드 치환
        for key in ("roles", "problems", "actions", "results", "technologies"):
            if key in facts and isinstance(facts[key], list):
                facts[key] = [self.encode_text(v) for v in facts[key]]

        # insights 치환
        enc["allowed_insights"] = [self.encode_text(v) for v in enc.get("allowed_insights", [])]

        return enc

    def to_mapping_dict(self) -> list[dict]:
        """PII Mapping Schema 호환 dict 반환."""
        return [
            {
                "placeholder": m.placeholder,
                "real_value": m.real_value,
                "category": m.category,
                "level": m.level,
            }
            for m in self.mappings
        ]
