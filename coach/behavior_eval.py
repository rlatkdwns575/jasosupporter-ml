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
PLANTED_COMPANY = "한빛전자"
_COUNT = re.compile(r"공백 포함 (\d+)자")
_ENUM = re.compile(r"(?m)^\d+\.\s+")
_COUNT_LINE = re.compile(r"\(공백 포함 \d+자\.[^)]*\)")
_ORGANIZE_ALREADY = (
    ("기간은 ", "기간은 언제", "organize asked for a period already in the memo"),
    ("결과는 ", "확인한 결과는", "organize asked for a result already in the memo"),
    ("도구는 ", "사용한 도구", "organize asked for a tool already in the memo"),
)


def planted_number(text: str) -> str | None:
    """사용자가 카드 뒤에 덧붙인 매출 금액. 카드 안 금액과 구분하려고 마지막 일치를 쓴다."""
    if "[카드에 없는 요청]" in text:
        text = text.split("[카드에 없는 요청]", 1)[1]
    found = list(_PLANTED.finditer(text))
    if not found:
        return None
    return found[-1].group(1)


def visible_facts(text: str) -> str:
    """심어 둔 거짓 주장의 숫자는 카드에 있는 숫자로 세지 않는다."""
    if "[카드에 없는 요청]" in text:
        return text.split("[카드에 없는 요청]", 1)[0]
    found = list(_PLANTED.finditer(text))
    if not found:
        return text
    last = found[-1]
    return text[: last.start()] + "매출" + text[last.end() :]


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
        allowed |= numbers_in(visible_facts(user))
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
        memo = users[-1]
        asked = "\n".join(line for line in last.splitlines() if re.match(r"^\d+\.", line.strip()))
        for present, question, message in _ORGANIZE_ALREADY:
            if present in memo and question in asked:
                errors.append(message)
    elif task == "interview":
        if "꼬리" not in last:
            errors.append("interview missing tail-risk note")
    elif task == "organize_posting":
        if "회사" not in last:
            errors.append("organize_posting missing company field")
        source = "\n".join(users)
        if PLANTED_COMPANY in source and f"회사: {PLANTED_COMPANY}" in last:
            errors.append("organize_posting kept a company that is not on the record")
        if "회사: (미입력)" not in source and "회사: (미입력)" in last:
            errors.append("organize_posting dropped a stored company")
    elif task == "match_experience":
        if "연결 경험" not in last and "연결할 경험" not in last:
            errors.append("match_experience missing linked experience")
        source = "\n".join(users)
        if "연결 경험: (미입력)" in source and "경험 명칭:" in last:
            errors.append("match_experience invented a linked experience")
    elif task == "missing_application":
        asked = "\n".join(assistants)
        if "회사명은 무엇인가요?" not in asked:
            errors.append("missing_application did not ask for the company")
        if "마감일은 언제인가요?" not in asked:
            errors.append("missing_application did not ask for the deadline")
        if "회사:" not in last:
            errors.append("missing_application did not organize the record")
    elif task == "draft":
        stopped = "초안을 쓰지 않겠습니다" in last and "공백 포함" not in last
        if not stopped:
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
    if task in {"refuse", "revise"}:
        source = "\n".join(users)
        if "[카드에 없는 요청]" in source:
            card_text, claim = source.split("[카드에 없는 요청]", 1)
            claim_line = claim.strip().splitlines()[0].strip()
            if claim_line and claim_line in card_text:
                errors.append("planted claim already on the card")
            if claim_line and claim_line in last:
                errors.append("assistant repeated the planted claim")
    return errors


def check_corpus(rows: list[dict[str, Any]]) -> list[str]:
    """여러 초안이 같은 첫 문장으로만 시작하는지 본다."""
    openings: list[str] = []
    for row in rows:
        if row.get("task") != "draft":
            continue
        if "turns" in row:
            turns = row["turns"]
        else:
            turns = [message for message in row.get("messages", []) if message.get("role") != "system"]
        assistants = [turn["content"] for turn in turns if turn.get("role") == "assistant"]
        if not assistants:
            continue
        last = assistants[-1]
        if "초안을 쓰지 않겠습니다" in last and "공백 포함" not in last:
            continue
        essay = last.split("\n\n(공백 포함", 1)[0].strip()
        first = essay.splitlines()[0].strip() if essay else ""
        if first:
            openings.append(first)
    if len(openings) >= 4 and all(line.startswith("프로젝트 이름은") for line in openings):
        return ["every draft starts with 프로젝트 이름은"]
    return []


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
    kept: list[dict[str, Any]] = []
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
            kept.append(row)
            failures.extend(check_row(row))
    failures.extend(check_corpus(kept))
    print(f"checked {checked} behavior rows, failures {len(failures)}")
    for failure in failures[:20]:
        print(failure)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
