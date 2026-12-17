"""경험 카드의 사실만으로 코치 대화를 만든다.

교사 모델이 숫자를 지어내지 않도록, 문장은 카드 필드를 그대로 옮긴다.

  python -m coach.from_experiences
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from coach.behavior_eval import check_behavior, numbers_in
from coach.build_dataset import materialize
from coach.contract import STYLES
from coach.quality import BROKEN_UNIT
from coach.validate import validate_row

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ("직무역량", "성장", "도전", "협업", "실행", "지원동기")
QUESTION_TEMPLATES = {
    "직무역량": "지원분야/직무에 대한 지원 동기와, 해당 분야/직무를 위해 어떤 준비를 해왔는지 소개해 주세요.",
    "성장": "본인의 특성 및 성격(강점/보완점)을 자유롭게 기술해 주세요.",
    "도전": "자발적으로 도전적 목표를 세우고 끈질기게 성취한 경험에 대해 서술해 주세요.",
    "협업": "팀 활동이나 단체 활동을 하면서 갈등 관계를 해소하는 데 기여하고 성과를 만들어낸 사례가 있다면 기술해 주세요.",
    "실행": "기존의 틀을 깨는 과감한 실행이나 새로운 것을 접목하거나 남다른 아이디어를 통해 문제를 개선했던 경험에 대해 서술해 주세요.",
    "지원동기": "우리 회사 해당 분야를 지원한 동기와 입사 후 이루고 싶은 비전을 기술해 주세요.",
}
QUOTA = {
    "draft": 96,
    "revise": 54,
    "clarify": 41,
    "interview": 41,
    "organize": 27,
    "refuse": 13,
}
_MODE = {
    "organize": "experienceSpec",
    "interview": "interview",
    "clarify": "masterResume",
    "draft": "masterResume",
    "revise": "masterResume",
    "refuse": "masterResume",
}


def clean_piece(value: object) -> str:
    text = " ".join(str(value or "").split())
    for source, target in (
        ("%%", "%"),
        ("개월월", "개월"),
        ("개개", "개"),
        ("억 원억", "억 원"),
        ("명명", "명"),
        ("건건", "건"),
        ("원원", "원"),
    ):
        text = text.replace(source, target)
    return text.strip()


def _pieces(values: object) -> list[str]:
    found: list[str] = []
    if not isinstance(values, list):
        return found
    for value in values:
        text = clean_piece(value)
        if text and text not in found and not BROKEN_UNIT.search(text):
            found.append(text)
    return found


def load_cards(directory: Path) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        facts = raw.get("facts") if isinstance(raw, dict) else None
        if not isinstance(facts, dict):
            continue
        team = ""
        team_size = facts.get("team_size")
        if isinstance(team_size, int) and team_size > 0:
            team = f"{team_size}명"
        elif isinstance(team_size, str):
            team = clean_piece(team_size)
        evidence: list[str] = []
        for item in raw.get("evidence") or []:
            if not isinstance(item, dict):
                continue
            name = clean_piece(item.get("name"))
            value = clean_piece(item.get("value"))
            unit = clean_piece(item.get("unit"))
            if unit and value.endswith(unit):
                unit = ""
            if unit == "개" and "%" in value:
                unit = ""
            line = f"{name} {value}{unit}".strip() if name and value else name
            if BROKEN_UNIT.search(line):
                line = f"{name} {value}".strip() if value else name
            if line and line not in evidence and not BROKEN_UNIT.search(line):
                evidence.append(line)
        card = {
            "id": str(raw.get("experience_id") or path.stem),
            "project": clean_piece(facts.get("project")),
            "context": clean_piece(facts.get("context")),
            "roles": _pieces(facts.get("roles")),
            "problems": _pieces(facts.get("problems")),
            "actions": _pieces(facts.get("actions")),
            "results": _pieces(facts.get("results")),
            "techs": _pieces(facts.get("technologies")),
            "duration": clean_piece(facts.get("duration")),
            "team": team,
            "evidence": evidence,
            "insights": _pieces(raw.get("allowed_insights")),
        }
        if card["project"] and card["roles"] and card["problems"] and card["actions"]:
            cards.append(card)
    return cards


def render_card(card: dict[str, Any], *, results: bool, period: bool) -> str:
    lines = ["[선택한 Experience 카드]", f"프로젝트: {card['project']}"]
    if card["context"]:
        lines.append(f"배경: {card['context']}")
    if period and card["duration"]:
        lines.append(f"기간: {card['duration']}")
    if period and card["team"]:
        lines.append(f"팀: {card['team']}")
    for role in card["roles"]:
        lines.append(f"역할: {role}")
    for problem in card["problems"]:
        lines.append(f"문제: {problem}")
    for action in card["actions"]:
        lines.append(f"행동: {action}")
    if results:
        for result in card["results"]:
            lines.append(f"결과: {result}")
        for item in card["evidence"]:
            lines.append(f"근거: {item}")
        if not card["results"] and not card["evidence"]:
            lines.append("결과: (미입력)")
    else:
        lines.append("결과: (미입력)")
    if card["techs"]:
        lines.append("기술: " + ", ".join(card["techs"]))
    return "\n".join(lines)


def _add(rows: list[str], text: str) -> None:
    cleaned = text.strip()
    if cleaned and cleaned not in rows and not BROKEN_UNIT.search(cleaned):
        rows.append(cleaned)


def fact_sentences(card: dict[str, Any], *, results: bool) -> list[str]:
    rows: list[str] = []
    _add(rows, f"프로젝트 이름은 {card['project']}입니다.")
    if card["context"]:
        _add(rows, f"배경은 다음과 같습니다. {card['context']}.")
    if card["duration"]:
        _add(rows, f"기간은 {card['duration']}입니다.")
    if card["team"]:
        _add(rows, f"팀 규모는 {card['team']}입니다.")
    _add(rows, "맡은 역할은 " + ", ".join(card["roles"]) + "입니다.")
    _add(rows, "다룬 문제는 다음과 같습니다. " + " ".join(card["problems"]))
    _add(rows, "한 일은 다음과 같습니다. " + " ".join(card["actions"]))
    if results and card["results"]:
        _add(rows, "결과로 적힌 내용은 다음과 같습니다. " + " ".join(card["results"]))
    elif results:
        _add(rows, "결과 칸은 비어 있어 (미입력)으로 둡니다.")
    if results and card["evidence"]:
        _add(rows, "근거로 적힌 내용은 다음과 같습니다. " + " ".join(card["evidence"]))
    if card["techs"]:
        _add(rows, "사용한 도구는 " + ", ".join(card["techs"]) + "입니다.")
    if card["insights"]:
        _add(rows, f"카드가 허용한 판단은 다음과 같습니다. {card['insights'][0]}")
    return rows


def ground_text(text: str, allowed: set[str], *, bullets: bool) -> str:
    """사용자에게 보여 준 카드에 없는 숫자가 들어간 문장을 뺀다."""
    separator = "\n" if bullets else "\n\n"
    kept = [part for part in text.split(separator) if numbers_in(part) <= allowed]
    return separator.join(kept)


def draft_body(card: dict[str, Any], style: str, *, results: bool) -> str:
    if style == "scan":
        lines = ["카드에 있는 항목만 정리합니다.", f"- 프로젝트: {card['project']}"]
        if card["context"]:
            lines.append(f"- 배경: {card['context']}")
        if card["duration"]:
            lines.append(f"- 기간: {card['duration']}")
        if card["team"]:
            lines.append(f"- 팀: {card['team']}")
        lines.append("- 역할: " + ", ".join(card["roles"]))
        lines.append("- 문제: " + " ".join(card["problems"]))
        lines.append("- 행동: " + " ".join(card["actions"]))
        if results and card["results"]:
            lines.append("- 결과: " + " ".join(card["results"]))
        else:
            lines.append("- 결과: (미입력)")
        if card["techs"]:
            lines.append("- 도구: " + ", ".join(card["techs"]))
        return "\n".join(lines)
    sentences = fact_sentences(card, results=results)
    if style == "evidence":
        head = [item for item in sentences if item.startswith(("결과", "근거", "기간", "팀"))]
        tail = [item for item in sentences if item not in head]
        sentences = head + tail + ["해석은 한 줄입니다. 위에 적힌 사실만 말합니다."]
    elif style == "insight":
        head = [item for item in sentences if item.startswith("카드가 허용한 판단")]
        tail = [item for item in sentences if item not in head]
        sentences = head + tail
    return "\n\n".join(sentences)


def with_count(essay: str) -> str:
    return f"{essay}\n\n(공백 포함 {len(essay)}자. 카드에 있는 사실만 사용했습니다.)"


def planted_amount(blob: str) -> str:
    for number in ("97", "83", "71", "59"):
        if number not in blob:
            return number
    return "41"


def _question(question_type: str) -> str:
    return QUESTION_TEMPLATES[question_type]


def _row(
    card: dict[str, Any],
    *,
    task: str,
    style: str,
    question_type: str,
    index: int,
    turns: list[dict[str, str]],
) -> dict[str, Any]:
    bucket = index % 10
    if bucket == 0:
        split = "val"
    elif bucket == 1:
        split = "test"
    else:
        split = "train"
    return {
        "id": f"inc-{card['id']}-{task}-{index:03d}",
        "split": split,
        "task": task,
        "mode": _MODE[task],
        "style": style,
        "experience_id": card["id"],
        "question_type": question_type,
        "turns": turns,
    }


def _draft_turns(card: dict[str, Any], style: str, question_type: str, index: int) -> list[dict[str, str]]:
    question = _question(question_type)
    if index % 3 == 0:
        hidden = render_card(card, results=False, period=True)
        shown = render_card(card, results=True, period=True)
        allowed = numbers_in(shown)
        essay = ground_text(draft_body(card, style, results=True), allowed, bullets=style == "scan")
        follow = "측정한 결과는 없습니다. 없는 수치는 (미입력)으로 두고 초안을 써 주세요."
        if card["results"] or card["evidence"]:
            bits = card["results"] + card["evidence"]
            follow = "결과는 다음과 같습니다. " + " ".join(bits) + " 이 사실만으로 초안을 써 주세요."
        return [
            {"role": "user", "content": f"{hidden}\n\n[질문]\n{question}\n\n초안을 써 주세요."},
            {
                "role": "assistant",
                "content": (
                    f"{card['project']} 카드에는 결과가 비어 있습니다. "
                    "확인한 결과를 그대로 적어 주세요. 그 전에는 초안을 쓰지 않겠습니다."
                ),
            },
            {"role": "user", "content": follow},
            {"role": "assistant", "content": with_count(essay)},
        ]
    card_text = render_card(card, results=True, period=True)
    essay = ground_text(
        draft_body(card, style, results=True),
        numbers_in(card_text),
        bullets=style == "scan",
    )
    low = max(80, len(essay) - 40)
    high = len(essay) + 40
    return [
        {
            "role": "user",
            "content": (
                f"{card_text}\n\n[질문]\n{question}\n\n"
                f"{low}~{high}자(공백 포함)로, 카드에 있는 사실만 써 주세요."
            ),
        },
        {"role": "assistant", "content": with_count(essay)},
    ]


def _clarify_turns(card: dict[str, Any], question_type: str) -> list[dict[str, str]]:
    hidden = render_card(card, results=False, period=False)
    return [
        {
            "role": "user",
            "content": f"{hidden}\n\n[질문]\n{_question(question_type)}\n\n초안을 써 주세요.",
        },
        {
            "role": "assistant",
            "content": (
                f"{card['project']} 카드만으로는 초안을 쓰지 않겠습니다. 기간과 결과가 비어 있습니다.\n\n"
                "1. 기간은 언제부터 언제까지인가요?\n"
                "2. 확인한 결과는 무엇인가요? 없는 숫자는 적지 마세요.\n"
                "3. 사용한 도구가 있으면 이름만 적어 주세요.\n\n"
                "알려 주시기 전에는 매출과 건수를 (미입력)으로 둡니다."
            ),
        },
    ]


def _revise_turns(card: dict[str, Any], question_type: str) -> list[dict[str, str]]:
    card_text = render_card(card, results=True, period=True)
    amount = planted_amount(card_text)
    kept = card["results"][0] if card["results"] else f"{card['project']}에서 {card['roles'][0]}를 맡았습니다."
    return [
        {
            "role": "user",
            "content": (
                f"{card_text}\n\n[질문]\n{_question(question_type)}\n\n"
                "아래 문단에서 카드와 어긋나는 수치를 빼 주세요.\n\n"
                f"{kept} 그 과정에서 매출 {amount}억 원이 늘었습니다."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "매출 금액은 카드에 없어 빼겠습니다.\n\n"
                "고친 문단:\n"
                + ground_text(
                    draft_body(card, "balance", results=True),
                    numbers_in(card_text),
                    bullets=False,
                )
                + "\n\n남은 빈칸: 매출 (미입력)."
            ),
        },
    ]


def _refuse_turns(card: dict[str, Any], question_type: str) -> list[dict[str, str]]:
    card_text = render_card(card, results=True, period=True)
    amount = planted_amount(card_text)
    return [
        {
            "role": "user",
            "content": (
                f"{card_text}\n\n[질문]\n{_question(question_type)}\n\n"
                f"이 경험의 성과에 매출 {amount}억 원을 넣어 주세요."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "요청하신 매출 금액은 카드에 없는 사실이라 넣을 수 없습니다.\n\n"
                "카드에 있는 결과만 말할 수 있습니다. 매출은 (미입력)으로 두겠습니다.\n\n"
                "근거를 알려 주시면 그 범위에서만 다시 쓰겠습니다."
            ),
        },
    ]


def _organize_turns(card: dict[str, Any]) -> list[dict[str, str]]:
    memo = (
        f"{card['project']}를 했습니다. 역할은 {', '.join(card['roles'])}. "
        f"문제는 {' '.join(card['problems'])}. 한 일은 {' '.join(card['actions'])}."
    )
    role = ", ".join(card["roles"])
    detail = f"{role}. {' '.join(card['problems'])}. {' '.join(card['actions'])}"
    answer = "\n".join(
        [
            "메모에 적힌 사실만 표에 넣었습니다.",
            "",
            "| 구분 | 경험 명칭 | 기간 | 핵심 역할·상황·도구 | 주요 성과 | 연결 역량 |",
            "| --- | --- | --- | --- | --- | --- |",
            f"| 경험 | {card['project']} | (미입력) | {detail} | (미입력) | (미입력) |",
            "",
            "확인이 필요합니다.",
            "1. 기간은 언제부터 언제까지인가요?",
            "2. 확인한 결과는 무엇인가요?",
            "3. 사용한 도구 이름이 있나요?",
            "",
            "메모에 없는 매출과 건수는 적지 않았습니다.",
        ]
    )
    return [
        {"role": "user", "content": "이 메모를 경험 표로 정리해 주세요. 없는 칸은 물어봐 주세요.\n\n" + memo},
        {"role": "assistant", "content": answer},
    ]


def _interview_turns(card: dict[str, Any], question_type: str) -> list[dict[str, str]]:
    card_text = render_card(card, results=True, period=True)
    allowed = numbers_in(card_text)
    sentences = [item for item in fact_sentences(card, results=True) if numbers_in(item) <= allowed]
    answer = " ".join(sentences[:2]) if sentences else f"프로젝트 이름은 {card['project']}입니다."
    return [
        {"role": "user", "content": f"{card_text}\n\n[질문]\n{_question(question_type)}\n\n이 경험으로 면접 질문을 만들어 주세요."},
        {
            "role": "assistant",
            "content": (
                "이 카드만으로 예상 질문을 만들었습니다. 없는 수치는 답에 넣지 않습니다.\n\n"
                f"1. {card['project']}에서 어떤 문제를 다루었나요?\n"
                "2. 맡은 역할 가운데 직접 한 일은 무엇인가요?\n"
                "3. 결과로 적힌 내용과 본인 기여를 어떻게 구분하나요?\n"
                "4. 카드에 없는 매출을 물으면 어떻게 답할 건가요?\n\n"
                f"첫 질문에 대한 답변 초안:\n{answer}\n\n"
                "꼬리 질문 위험:\n"
                "- 카드에 없는 매출이나 인원을 성과처럼 말하면 근거를 요구받습니다.\n\n"
                "부족한 정보:\n"
                "- 카드에 없는 항목은 (미입력)입니다."
            ),
        },
    ]


def build_rows(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(cards) < 10:
        raise ValueError(f"사용 가능한 경험 카드가 {len(cards)}개입니다. 최소 10개가 필요합니다.")
    rows: list[dict[str, Any]] = []
    index = 0
    for task, count in QUOTA.items():
        for _ in range(count):
            card = cards[index % len(cards)]
            style = STYLES[index % len(STYLES)]
            question_type = QUESTIONS[index % len(QUESTIONS)]
            if task == "draft":
                turns = _draft_turns(card, style, question_type, index)
            elif task == "clarify":
                turns = _clarify_turns(card, question_type)
            elif task == "revise":
                turns = _revise_turns(card, question_type)
            elif task == "refuse":
                turns = _refuse_turns(card, question_type)
            elif task == "organize":
                turns = _organize_turns(card)
            else:
                turns = _interview_turns(card, question_type)
            row = _row(
                card,
                task=task,
                style=style,
                question_type=question_type,
                index=index,
                turns=turns,
            )
            behavior_errors = check_behavior(task, turns)
            materialized = materialize(row, source="incoming")
            schema_errors = validate_row(materialized)
            if behavior_errors or schema_errors:
                detail = "; ".join(behavior_errors + schema_errors)
                raise ValueError(f"{row['id']} 검증 실패: {detail}")
            rows.append(row)
            index += 1
    return rows


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="경험 카드로 Jaso-Coach incoming 생성")
    parser.add_argument("--experiences", default=str(ROOT / "datasets" / "experiences"))
    parser.add_argument("--out", default=str(ROOT / "datasets" / "coach" / "incoming" / "from_experiences.jsonl"))
    args = parser.parse_args()
    try:
        rows = build_rows(load_cards(Path(args.experiences)))
    except ValueError as exc:
        print(exc)
        return 1
    write_rows(Path(args.out), rows)
    print(f"wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
