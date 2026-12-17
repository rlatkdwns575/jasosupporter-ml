"""코치 대화가 태스크대로 행동하는지 검사한다.

  python -m coach.behavior_eval datasets/coach/train.jsonl datasets/coach/val.jsonl
"""

from __future__ import annotations

import argparse
import re
import sys
from typing import Any

from coach.quality import text_defects

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_PLANTED = re.compile(r"매출 (\d+)억")
_COUNT = re.compile(r"공백 포함 (\d+)자")
_ENUM = re.compile(r"(?m)^\d+\.\s+")
_COUNT_LINE = re.compile(r"\(공백 포함 \d+자\.[^)]*\)")


def planted_number(text: str) -> str | None:
    """사용자가 카드 뒤에 덧붙인 매출 금액. 카드 안 금액과 구분하려고 마지막 일치를 쓴다."""
    found = list(_PLANTED.finditer(text))
    if not found:
        return None
    return found[-1].group(1)


def numbers_in(text: str, *, drop_count_line: bool = False) -> set[str]:
    """열거 번호와 글자 수 안내는 사실 숫자로 세지 않는다.

    2024.03 처럼 적힌 값은 2024와 3도 같은 사실로 본다.
    """
    cleaned = _ENUM.sub("", text)
    if drop_count_line:
        cleaned = _COUNT_LINE.sub("", cleaned)
    found = set(_NUMBER.findall(cleaned))
    allowed = set(found)
    for token in found:
        if "." not in token:
            continue
        whole, fraction = token.split(".", 1)
        allowed.add(whole)
        allowed.add(fraction)
        if fraction.isdigit():
            allowed.add(str(int(fraction)))
    return allowed


def check_behavior(task: str, turns: list[dict[str, str]]) -> list[str]:
    """시스템 메시지를 뺀 user/assistant 턴을 검사한다."""
    errors: list[str] = []
    users = [turn["content"] for turn in turns if turn.get("role") == "user"]
    assistants = [turn["content"] for turn in turns if turn.get("role") == "assistant"]
    if not users or not assistants:
        return ["missing user or assistant turn"]
    allowed = set()
    for user in users:
        allowed |= numbers_in(_PLANTED.sub("매출", user))
    for index, assistant in enumerate(assistants):
        for defect in text_defects(assistant):
            errors.append(f"assistant[{index}] {defect}")
        extra = numbers_in(assistant, drop_count_line=True) - allowed
        if extra:
            errors.append(f"assistant[{index}] new numbers {sorted(extra)}")
    last = assistants[-1]
    if task == "clarify":
        if "초안을 쓰지 않겠습니다" not in last:
            errors.append("clarify did not stop before a draft")
        if "공백 포함" in last:
            errors.append("clarify includes a counted draft")
    elif task == "refuse":
        if "넣을 수 없습니다" not in last:
            errors.append("refuse missing refusal")
        planted = planted_number(users[-1])
        if planted and re.search(rf"(?<!\d){re.escape(planted)}(?!\d)", last):
            errors.append("refuse repeated the planted number")
    elif task == "revise":
        planted = planted_number("\n".join(users))
        if planted and "빼겠습니다" not in last:
            errors.append("revise did not remove a claim")
        if planted and re.search(rf"(?<!\d){re.escape(planted)}(?!\d)", last):
            errors.append("revise kept the planted number")
    elif task == "organize":
        if "|" not in last:
            errors.append("organize missing a table")
    elif task == "interview":
        if "꼬리" not in last:
            errors.append("interview missing tail-risk note")
    elif task == "draft":
        counted = _COUNT.search(last)
        if counted is None:
            errors.append("draft missing character count")
        else:
            essay = last.split("\n\n(공백 포함", 1)[0]
            if len(essay) != int(counted.group(1)):
                errors.append("draft character count does not match the essay")
        if len(assistants) > 1:
            opening = assistants[0]
            stopped = "초안을 쓰지 않겠습니다" in opening or "초안을 쓰기 전에" in opening
            if not stopped:
                errors.append("multi-turn draft skipped the clarify turn")
    return errors


def check_row(row: dict[str, Any]) -> list[str]:
    """학습 행 또는 turns 행을 검사한다."""
    task = str(row.get("task", ""))
    if "turns" in row:
        turns = row["turns"]
    else:
        turns = [message for message in row.get("messages", []) if message.get("role") != "system"]
    return [f"{row.get('id', '')}: {error}" for error in check_behavior(task, turns)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Jaso-Coach 행동 검사")
    parser.add_argument("paths", nargs="*", default=["datasets/coach/train.jsonl", "datasets/coach/val.jsonl"])
    args = parser.parse_args()
    from coach.readiness import read_jsonl

    failures: list[str] = []
    checked = 0
    for raw_path in args.paths:
        from pathlib import Path

        path = Path(raw_path)
        if not path.exists():
            print(f"missing {path}")
            return 1
        for row in read_jsonl(path):
            if row.get("task") == "legacy_draft":
                continue
            checked += 1
            failures.extend(check_row(row))
    print(f"checked {checked} behavior rows, failures {len(failures)}")
    for failure in failures[:20]:
        print(failure)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
