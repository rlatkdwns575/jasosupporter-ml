"""코치 JSONL 한 행의 구조 검사."""

from __future__ import annotations

from typing import Any

from coach.contract import LEGACY_TASK, MODES, QUESTION_TYPES, STYLES, TASKS, build_system
from coach.quality import BROKEN_UNIT, text_defects

_ROLES = {"system", "user", "assistant"}


def validate_row(row: dict[str, Any], *, strict_system: bool = True) -> list[str]:
    """오류 메시지 목록. 비어 있으면 통과."""
    errors: list[str] = []
    row_id = str(row.get("id", ""))
    if not row_id:
        errors.append("missing id")

    task = row.get("task")
    if task not in TASKS and task != LEGACY_TASK:
        errors.append(f"unknown task: {task}")
    mode = row.get("mode")
    if mode not in MODES:
        errors.append(f"unknown mode: {mode}")
    style = row.get("style")
    if style not in STYLES:
        errors.append(f"unknown style: {style}")

    question_type = row.get("question_type")
    if question_type is not None and question_type not in QUESTION_TYPES:
        errors.append(f"unknown question_type: {question_type}")

    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 3:
        errors.append("messages must contain system, user, and assistant")
        return errors

    roles = [message.get("role") for message in messages]
    if roles[0] != "system":
        errors.append("first message must be system")
    if roles[-1] != "assistant":
        errors.append("last message must be assistant")
    for index, message in enumerate(messages):
        role = message.get("role")
        content = message.get("content")
        if role not in _ROLES:
            errors.append(f"bad role at {index}: {role}")
        if not isinstance(content, str) or not content.strip():
            errors.append(f"empty content at {index}")
        if index > 0 and role == "system":
            errors.append("system message only allowed at index 0")
        if index > 0 and role == roles[index - 1]:
            errors.append(f"repeated role at {index}: {role}")

    if strict_system and mode in MODES and style in STYLES:
        expected = build_system(str(mode), str(style))
        actual = messages[0].get("content")
        if actual != expected:
            errors.append("system content does not match coach.contract.build_system")

    for index, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, str):
            continue
        role = message.get("role")
        if role == "assistant":
            for defect in text_defects(content):
                errors.append(f"assistant[{index}] {defect}")
        elif BROKEN_UNIT.search(content):
            errors.append(f"{role}[{index}] broken_unit")
    return errors
