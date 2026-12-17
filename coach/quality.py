"""코치 답변에서 학습하면 안 되는 표면 결함을 찾는다."""

from __future__ import annotations

import re
from collections import Counter

HANGUL = re.compile(r"[가-힣]")
# goldgen 1.7B 출력에 반복된 단위. "12건", "15%" 는 통과한다.
BROKEN_UNIT = re.compile(r"%%|개월월|개개|억 원억|명명|건건|원원")


def repeated_block(text: str) -> bool:
    """같은 문단이나 긴 줄이 두 번 이상 반복되면 True."""
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if len(part.strip()) >= 40]
    if any(count >= 2 for count in Counter(paragraphs).values()):
        return True
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) >= 40]
    return any(count >= 2 for count in Counter(lines).values())


def text_defects(text: str) -> list[str]:
    """답변 문자열의 결함 코드. 비어 있으면 통과."""
    reasons: list[str] = []
    if BROKEN_UNIT.search(text):
        reasons.append("broken_unit")
    if repeated_block(text):
        reasons.append("repeated_block")
    if len(HANGUL.findall(text)) < 8:
        reasons.append("too_little_korean")
    return reasons


def conversation_defects(messages: list) -> list[str]:
    """레거시 행 전체. 깨진 단위는 사용자 카드에 있어도 버린다."""
    reasons: list[str] = []
    assistant = ""
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        if BROKEN_UNIT.search(content) and "broken_unit" not in reasons:
            reasons.append("broken_unit")
        if message.get("role") == "assistant":
            assistant = content
    reasons.extend(defect for defect in text_defects(assistant) if defect not in reasons)
    return reasons
