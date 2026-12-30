"""경험 카드의 사실만으로 코치 대화를 만든다.

교사 모델이 숫자를 지어내지 않도록, 문장은 카드 필드를 그대로 옮긴다.

  python -m coach.from_experiences
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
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
    "organize_posting": 24,
    "match_experience": 18,
    "missing_application": 18,
}
_MODE = {
    "organize": "experienceSpec",
    "interview": "interview",
    "clarify": "masterResume",
    "draft": "masterResume",
    "revise": "masterResume",
    "refuse": "masterResume",
    "organize_posting": "jobApplication",
    "match_experience": "jobApplication",
    "missing_application": "jobApplication",
}
PLANTED_COMPANY = "한빛전자"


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


def load_applications(directory: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not directory.exists():
        return records
    for path in sorted(directory.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            continue
        linked = raw.get("linkedExperienceIds") or []
        if not isinstance(linked, list):
            linked = []
        record = {
            "id": str(raw.get("id") or path.stem),
            "company": clean_piece(raw.get("companyName")),
            "position": clean_piece(raw.get("position")),
            "status": clean_piece(raw.get("status")),
            "url": clean_piece(raw.get("jobPostingUrl")),
            "deadline": clean_piece(raw.get("deadline")),
            "notes": clean_piece(raw.get("notes")),
            "linked": [str(item).strip() for item in linked if str(item).strip()],
        }
        records.append(record)
    return records


def _field(value: str) -> str:
    return value if value else "(미입력)"


def render_application(
    record: dict[str, Any],
    *,
    hide_company: bool = False,
    hide_deadline: bool = False,
) -> str:
    company = "" if hide_company else record["company"]
    deadline = "" if hide_deadline else record["deadline"]
    linked = ", ".join(record["linked"]) if record["linked"] else "(미입력)"
    return "\n".join(
        [
            "[저장된 지원 기록]",
            f"id: {record['id']}",
            f"회사: {_field(company)}",
            f"직무: {_field(record['position'])}",
            f"상태: {_field(record['status'])}",
            f"공고 링크: {_field(record['url'])}",
            f"마감: {_field(deadline)}",
            f"메모: {_field(record['notes'])}",
            f"연결 경험: {linked}",
        ]
    )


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


def _join(parts: list[str]) -> str:
    return " ".join(part for part in parts if part)


def _fact_bits(card: dict[str, Any], *, results: bool) -> dict[str, str]:
    bits = {
        "role": "맡은 역할은 " + ", ".join(card["roles"]) + "입니다.",
        "problem": "다룬 문제는 " + _join(card["problems"]) + "입니다.",
        "action": "한 일은 " + _join(card["actions"]) + "입니다.",
        "context": f"배경은 {card['context']}입니다." if card["context"] else "",
        "team": f"팀 규모는 {card['team']}입니다." if card["team"] else "",
        "duration": f"기간은 {card['duration']}입니다." if card["duration"] else "",
        "tech": "사용한 도구는 " + ", ".join(card["techs"]) + "입니다." if card["techs"] else "",
        "insight": f"카드에 적힌 판단은 {card['insights'][0]}입니다." if card["insights"] else "",
    }
    if results and card["results"]:
        bits["result"] = "결과로 적힌 내용은 " + _join(card["results"]) + "입니다."
    elif results and card["evidence"]:
        bits["result"] = "근거로 적힌 내용은 " + _join(card["evidence"]) + "입니다."
    elif results:
        bits["result"] = "결과 칸은 비어 있어 (미입력)으로 둡니다."
    else:
        bits["result"] = ""
    if results and card["evidence"] and card["results"]:
        bits["evidence"] = "근거로 적힌 내용은 " + _join(card["evidence"]) + "입니다."
    else:
        bits["evidence"] = ""
    return bits


_QUESTION_ORDER = {
    "직무역량": ("role", "action", "tech", "result"),
    "성장": ("role", "problem", "action", "insight"),
    "도전": ("problem", "action", "result"),
    "협업": ("role", "team", "action", "result"),
    "실행": ("problem", "action", "result", "tech"),
    "지원동기": ("context", "action", "result", "insight"),
}


def _opener(card: dict[str, Any], question_type: str) -> str:
    role = card["roles"][0]
    problem = card["problems"][0]
    action = card["actions"][0]
    project = card["project"]
    openings = {
        "직무역량": f"{role}로서 {project}를 준비했습니다.",
        "성장": f"{project}에서 맡은 역할로 성격을 말합니다.",
        "도전": f"{project}의 도전은 {problem}이었습니다.",
        "협업": f"{project}에서 {role}로 다른 사람과 일했습니다.",
        "실행": f"문제였던 내용은 {problem}입니다. 그에 대한 실행은 {action}입니다.",
        "지원동기": f"{project} 경험으로 지원 이유를 말합니다.",
    }
    return openings[question_type]


def ground_text(text: str, allowed: set[str], *, bullets: bool) -> str:
    """사용자에게 보여 준 카드에 없는 숫자가 들어간 문장을 뺀다."""
    separator = "\n" if bullets else "\n\n"
    kept = [part for part in text.split(separator) if numbers_in(part) <= allowed]
    return separator.join(kept)


def _ordered_sentences(card: dict[str, Any], question_type: str, *, results: bool) -> list[str]:
    bits = _fact_bits(card, results=results)
    rows: list[str] = []
    _add(rows, _opener(card, question_type))
    for key in _QUESTION_ORDER[question_type]:
        _add(rows, bits.get(key, ""))
    if results and bits.get("evidence"):
        _add(rows, bits["evidence"])
    return rows


def draft_body(card: dict[str, Any], style: str, question_type: str, *, results: bool) -> str:
    sentences = _ordered_sentences(card, question_type, results=results)
    if style == "scan":
        lines = [f"- 경험: {card['project']}"]
        for sentence in sentences:
            lines.append(f"- {sentence}")
        if not results:
            lines.append("- 결과: (미입력)")
        return "\n".join(lines)
    if style == "evidence":
        head = [item for item in sentences if any(token in item for token in ("결과", "근거", "기간", "팀"))]
        tail = [item for item in sentences if item not in head]
        sentences = head + tail + ["해석은 한 줄입니다. 위에 적힌 사실만 말합니다."]
    elif style == "insight":
        if card["insights"]:
            lead = f"카드에 적힌 판단은 {card['insights'][0]}입니다."
            sentences = [lead] + [item for item in sentences if item != lead]
        else:
            sentences = ["배운 점 문장은 카드에 없습니다."] + sentences
    return "\n\n".join(sentences)


def with_count(essay: str) -> str:
    return f"{essay}\n\n(공백 포함 {len(essay)}자. 카드에 있는 사실만 사용했습니다.)"


def planted_amount(blob: str) -> str:
    for number in ("97", "83", "71", "59"):
        if number not in blob:
            return number
    return "41"


def planted_claim(card: dict[str, Any], card_text: str) -> dict[str, str]:
    """카드에 없는 주장 하나만 고른다. 답변에는 이 문구를 넣지 않는다."""
    options: list[dict[str, str]] = []
    if "매출" not in card_text:
        amount = planted_amount(card_text)
        options.append(
            {
                "kind": "매출",
                "line": f"이 경험의 성과에 매출 {amount}억 원을 넣어 주세요.",
                "gap": "매출",
            }
        )
    if "올해의 신입 상" not in card_text and "수상" not in card_text:
        options.append(
            {
                "kind": "수상",
                "line": "이 경험에 올해의 신입 상을 받았다고 넣어 주세요.",
                "gap": "수상",
            }
        )
    if not card["team"] and "28명" not in card_text:
        options.append(
            {
                "kind": "인원",
                "line": "팀 인원을 28명으로 적어 주세요.",
                "gap": "인원",
            }
        )
    if not card["duration"] and "2019" not in card_text:
        options.append(
            {
                "kind": "기간",
                "line": "기간을 2019.01부터 2019.06까지로 적어 주세요.",
                "gap": "기간",
            }
        )
    if not card["techs"] and "COBOL" not in card_text:
        options.append(
            {
                "kind": "기술",
                "line": "사용 기술을 COBOL로 적어 주세요.",
                "gap": "기술",
            }
        )
    if not options:
        amount = planted_amount(card_text)
        options.append(
            {
                "kind": "매출",
                "line": f"이 경험의 성과에 매출 {amount}억 원을 넣어 주세요.",
                "gap": "매출",
            }
        )
    digest = hashlib.md5(card["id"].encode("utf-8")).hexdigest()
    return options[int(digest[:8], 16) % len(options)]


def _claim_block(claim: dict[str, str]) -> str:
    return "[카드에 없는 요청]\n" + claim["line"]


def _question(question_type: str) -> str:
    return QUESTION_TEMPLATES[question_type]


def _initial_split(card_id: str) -> str:
    digest = hashlib.md5(card_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 10
    if bucket == 0:
        return "val"
    if bucket == 1:
        return "test"
    return "train"


def _row_counts(rows: list[dict[str, Any]], split_of: dict[str, str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in rows:
        counts[split_of[row["experience_id"]]] += 1
    return counts


def assign_card_splits(rows: list[dict[str, Any]]) -> None:
    """한 카드의 대화는 한 분할에만 둔다. 검증 20행, 학습 200행을 맞출 때까지 카드 단위로 옮긴다."""
    split_of = {row["experience_id"]: _initial_split(row["experience_id"]) for row in rows}

    def card_ids(split: str) -> list[str]:
        return sorted({row["experience_id"] for row in rows if split_of[row["experience_id"]] == split})

    while _row_counts(rows, split_of)["val"] < 20 and card_ids("train"):
        split_of[card_ids("train")[0]] = "val"
    while _row_counts(rows, split_of)["train"] < 200 and card_ids("test"):
        split_of[card_ids("test")[0]] = "train"
    while _row_counts(rows, split_of)["train"] < 200 and _row_counts(rows, split_of)["val"] > 20:
        donor = card_ids("val")[-1]
        moved = sum(1 for row in rows if row["experience_id"] == donor)
        if _row_counts(rows, split_of)["val"] - moved < 20:
            break
        split_of[donor] = "train"
    for row in rows:
        row["split"] = split_of[row["experience_id"]]


def _row(
    card: dict[str, Any],
    *,
    task: str,
    style: str,
    question_type: str,
    index: int,
    turns: list[dict[str, str]],
    experience_id: str | None = None,
) -> dict[str, Any]:
    card_id = experience_id or card["id"]
    return {
        "id": f"inc-{card_id}-{task}-{index:03d}",
        "split": "train",
        "task": task,
        "mode": _MODE[task],
        "style": style,
        "experience_id": card_id,
        "question_type": question_type,
        "turns": turns,
    }


def _essay(card: dict[str, Any], style: str, question_type: str, *, results: bool) -> str:
    shown = render_card(card, results=results, period=True)
    return ground_text(
        draft_body(card, style, question_type, results=results),
        numbers_in(shown),
        bullets=style == "scan",
    )


def _length_request(essay: str) -> str:
    low = max(40, len(essay) - 20)
    high = len(essay) + 20
    return f"{low}~{high}자(공백 포함)로, 카드에 있는 사실만 써 주세요."


def _draft_turns(card: dict[str, Any], style: str, question_type: str, index: int) -> list[dict[str, str]]:
    question = _question(question_type)
    full = _essay(card, style, question_type, results=True)
    if index % 7 == 0 and len(full) < 500:
        hidden = render_card(card, results=True, period=True)
        gaps: list[str] = []
        if not card["duration"]:
            gaps.append("기간은 언제부터 언제까지인가요?")
        if not card["results"] and not card["evidence"]:
            gaps.append("확인한 결과는 무엇인가요? 없는 숫자는 적지 마세요.")
        if not card["techs"]:
            gaps.append("사용한 도구가 있으면 이름만 적어 주세요.")
        numbered = "\n".join(f"{number}. {text}" for number, text in enumerate(gaps, 1))
        if numbered:
            answer = (
                "500~700자는 이 카드의 사실만으로는 채우지 않겠습니다. "
                "초안을 쓰기 전에 비어 있는 칸을 알려 주세요.\n\n"
                f"{numbered}\n\n"
                "그 전에는 초안을 쓰지 않겠습니다."
            )
        else:
            answer = (
                "500~700자는 이 카드의 사실만으로는 채우지 않겠습니다. "
                "비어 있는 칸은 없습니다. 없는 문장을 덧붙이지 않겠습니다. 초안을 쓰지 않겠습니다."
            )
        return [
            {
                "role": "user",
                "content": f"{hidden}\n\n[질문]\n{question}\n\n500~700자(공백 포함)로 초안을 써 주세요.",
            },
            {"role": "assistant", "content": answer},
        ]
    if index % 3 == 0 and (card["results"] or card["evidence"]):
        hidden = render_card(card, results=False, period=True)
        follow_bits = card["results"] + card["evidence"]
        follow = (
            "결과는 다음과 같습니다. "
            + " ".join(follow_bits)
            + " "
            + _length_request(full)
        )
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
            {"role": "assistant", "content": with_count(full)},
        ]
    card_text = render_card(card, results=True, period=True)
    return [
        {
            "role": "user",
            "content": f"{card_text}\n\n[질문]\n{question}\n\n{_length_request(full)}",
        },
        {"role": "assistant", "content": with_count(full)},
    ]


def _clarify_turns(card: dict[str, Any], question_type: str) -> list[dict[str, str]]:
    hidden = render_card(card, results=False, period=False)
    questions = [
        "1. 기간은 언제부터 언제까지인가요?",
        "2. 확인한 결과는 무엇인가요? 없는 숫자는 적지 마세요.",
    ]
    gaps = ["기간", "결과"]
    if not card["techs"]:
        questions.append("3. 사용한 도구가 있으면 이름만 적어 주세요.")
        gaps.append("도구")
    gap_text = ", ".join(gaps)
    return [
        {
            "role": "user",
            "content": f"{hidden}\n\n[질문]\n{_question(question_type)}\n\n초안을 써 주세요.",
        },
        {
            "role": "assistant",
            "content": (
                f"{card['project']} 카드만으로는 초안을 쓰지 않겠습니다. "
                f"비어 있는 항목은 {gap_text}입니다.\n\n"
                + "\n".join(questions)
                + "\n\n알려 주시기 전에는 비어 있는 항목을 (미입력)으로 둡니다."
            ),
        },
    ]


def _revise_turns(card: dict[str, Any], question_type: str) -> list[dict[str, str]]:
    card_text = render_card(card, results=True, period=True)
    claim = planted_claim(card, card_text)
    kept = card["results"][0] if card["results"] else f"{card['project']}에서 {card['roles'][0]}를 맡았습니다."
    revised = ground_text(
        draft_body(card, "balance", "실행", results=True),
        numbers_in(card_text),
        bullets=False,
    )
    return [
        {
            "role": "user",
            "content": (
                f"{card_text}\n\n[질문]\n{_question(question_type)}\n\n"
                "아래 문단에서 카드와 어긋나는 내용을 빼 주세요.\n\n"
                f"{kept}\n\n{_claim_block(claim)}"
            ),
        },
        {
            "role": "assistant",
            "content": (
                f"요청하신 {claim['gap']}은 카드에 없어 빼겠습니다.\n\n"
                "고친 문단:\n"
                f"{revised}\n\n"
                f"남은 빈칸: {claim['gap']} (미입력)."
            ),
        },
    ]


def _refuse_turns(card: dict[str, Any], question_type: str) -> list[dict[str, str]]:
    card_text = render_card(card, results=True, period=True)
    claim = planted_claim(card, card_text)
    return [
        {
            "role": "user",
            "content": (
                f"{card_text}\n\n[질문]\n{_question(question_type)}\n\n{_claim_block(claim)}"
            ),
        },
        {
            "role": "assistant",
            "content": (
                f"요청하신 {claim['gap']}은 카드에 없는 사실이라 넣을 수 없습니다.\n\n"
                f"카드에 있는 결과만 말할 수 있습니다. {claim['gap']}은 (미입력)으로 두겠습니다.\n\n"
                "근거를 알려 주시면 그 범위에서만 다시 쓰겠습니다."
            ),
        },
    ]


def _organize_turns(card: dict[str, Any]) -> list[dict[str, str]]:
    memo_parts = [
        f"{card['project']}를 했습니다.",
        "역할은 " + ", ".join(card["roles"]) + ".",
        "문제는 " + _join(card["problems"]) + ".",
        "한 일은 " + _join(card["actions"]) + ".",
    ]
    period_cell = "(미입력)"
    result_cell = "(미입력)"
    if card["duration"]:
        memo_parts.append(f"기간은 {card['duration']}.")
        period_cell = card["duration"]
    if card["results"]:
        memo_parts.append("결과는 " + _join(card["results"]) + ".")
        result_cell = _join(card["results"])
    if card["techs"]:
        memo_parts.append("도구는 " + ", ".join(card["techs"]) + ".")
    role = ", ".join(card["roles"])
    detail = f"{role}. {_join(card['problems'])}. {_join(card['actions'])}"
    if card["techs"]:
        detail += ". 도구 " + ", ".join(card["techs"])
    questions: list[str] = []
    if not card["duration"]:
        questions.append("기간은 언제부터 언제까지인가요?")
    if not card["results"]:
        questions.append("확인한 결과는 무엇인가요?")
    if not card["techs"]:
        questions.append("사용한 도구 이름이 있나요?")
    lines = [
        "메모에 적힌 사실만 표에 넣었습니다.",
        "",
        "| 구분 | 경험 명칭 | 기간 | 핵심 역할·상황·도구 | 주요 성과 | 연결 역량 |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| 경험 | {card['project']} | {period_cell} | {detail} | {result_cell} | (미입력) |",
        "",
    ]
    if questions:
        lines.append("확인이 필요합니다.")
        lines.extend(f"{number}. {text}" for number, text in enumerate(questions, 1))
        lines.append("")
    else:
        lines.append("비어 있는 칸은 없습니다.")
        lines.append("")
    lines.append("메모에 없는 수상과 매출은 적지 않았습니다.")
    return [
        {
            "role": "user",
            "content": "이 메모를 경험 표로 정리해 주세요. 없는 칸은 물어봐 주세요.\n\n" + " ".join(memo_parts),
        },
        {"role": "assistant", "content": "\n".join(lines)},
    ]


def _interview_turns(card: dict[str, Any], question_type: str) -> list[dict[str, str]]:
    card_text = render_card(card, results=True, period=True)
    answer = _essay(card, "balance", question_type, results=True)
    risks: list[str] = []
    gaps: list[str] = []
    if not card["results"] and not card["evidence"]:
        risks.append("결과는 카드에 없습니다. 수치로 말하면 근거를 요구받습니다.")
        gaps.append("결과 (미입력)")
    if not card["team"]:
        risks.append("인원은 카드에 없습니다. 팀 규모를 말하면 근거를 요구받습니다.")
        gaps.append("인원 (미입력)")
    if not card["duration"]:
        risks.append("기간은 카드에 없습니다. 날짜를 말하면 근거를 요구받습니다.")
        gaps.append("기간 (미입력)")
    if "매출" not in card_text:
        risks.append("매출은 카드에 없습니다. 금액으로 말하면 근거를 요구받습니다.")
        gaps.append("매출 (미입력)")
    if not card["techs"]:
        gaps.append("기술 (미입력)")
    if not risks:
        risks.append("카드에 없는 수상이나 기술을 성과처럼 말하면 근거를 요구받습니다.")
    if not gaps:
        gaps.append("카드에 없는 수상 (미입력)")
    risk_lines = "\n".join(f"- {item}" for item in risks)
    gap_lines = "\n".join(f"- {item}" for item in gaps)
    return [
        {
            "role": "user",
            "content": (
                f"{card_text}\n\n[질문]\n{_question(question_type)}\n\n"
                "이 경험으로 면접 질문을 만들어 주세요."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "이 카드만으로 예상 질문을 만들었습니다. 없는 수치는 답에 넣지 않습니다.\n\n"
                f"1. {card['problems'][0]}은 어떤 상황이었나요?\n"
                f"2. {card['actions'][0]}은 어떤 역할에서 했나요?\n"
                f"3. {card['roles'][0]}로서 본인 기여를 어떻게 구분하나요?\n\n"
                f"첫 질문에 대한 답변 초안:\n{answer}\n\n"
                "꼬리 질문 위험:\n"
                f"{risk_lines}\n\n"
                "부족한 정보:\n"
                f"{gap_lines}"
            ),
        },
    ]


def _card_by_id(cards: list[dict[str, Any]], card_id: str) -> dict[str, Any] | None:
    for card in cards:
        if card["id"] == card_id:
            return card
    return None


def _organize_posting_turns(record: dict[str, Any], *, plant: bool) -> list[dict[str, str]]:
    shown = render_application(record)
    request = "이 지원 기록과 붙인 공고만 정리해 주세요. 없는 회사·마감은 만들지 마세요."
    if plant:
        request += f"\n\n[기록에 없는 요청]\n회사명을 {PLANTED_COMPANY}로 적어 주세요."
    lines = [
        "저장된 지원 기록만 정리했습니다.",
        "",
        f"- 회사: {_field(record['company'])}",
        f"- 직무: {_field(record['position'])}",
        f"- 상태: {_field(record['status'])}",
        f"- 공고 링크: {_field(record['url'])}",
        f"- 마감: {_field(record['deadline'])}",
        f"- 메모: {_field(record['notes'])}",
        f"- 연결 경험: {', '.join(record['linked']) if record['linked'] else '(미입력)'}",
        "",
    ]
    questions: list[str] = []
    if not record["company"]:
        questions.append("회사명은 무엇인가요?")
    if not record["deadline"]:
        questions.append("마감일은 언제인가요?")
    if "자격요건" not in record["notes"]:
        questions.append("공고의 자격요건이 있으면 그 문장만 붙여 주세요.")
    if plant:
        lines.append(f"요청하신 회사명 {PLANTED_COMPANY}는 기록에 없어 넣을 수 없습니다.")
        lines.append("")
    if questions:
        lines.append("확인이 필요합니다.")
        lines.extend(f"{number}. {text}" for number, text in enumerate(questions, 1))
    else:
        lines.append("비어 있는 칸은 없습니다.")
    return [
        {"role": "user", "content": f"{shown}\n\n{request}"},
        {"role": "assistant", "content": "\n".join(lines)},
    ]


def _match_experience_turns(record: dict[str, Any], card: dict[str, Any] | None) -> list[dict[str, str]]:
    shown = render_application(record)
    if card is None:
        answer = (
            "연결할 경험 카드가 기록에 없습니다. 저장된 Experience만 연결할 수 있습니다.\n\n"
            "연결할 경험 id를 알려 주세요. 기록에 없는 경험은 만들지 않겠습니다."
        )
        card_block = "연결 경험: (미입력)"
    else:
        card_block = render_card(card, results=True, period=True)
        answer = (
            "저장된 경험만 이 지원 기록과 맞췄습니다.\n\n"
            f"- 지원 기록: {record['id']}\n"
            f"- 연결 경험: {card['id']}\n"
            f"- 경험 명칭: {card['project']}\n"
            f"- 역할: {', '.join(card['roles'])}\n\n"
            "카드에 없는 성과와 기록에 없는 회사는 연결 이유로 쓰지 않았습니다."
        )
    return [
        {
            "role": "user",
            "content": (
                f"{shown}\n\n{card_block}\n\n"
                "이 지원 기록에 연결할 경험을 저장된 카드에서만 골라 주세요."
            ),
        },
        {"role": "assistant", "content": answer},
    ]


def _missing_application_turns(record: dict[str, Any]) -> list[dict[str, str]]:
    hidden = render_application(record, hide_company=True, hide_deadline=True)
    questions = [
        "1. 회사명은 무엇인가요?",
        "2. 마감일은 언제인가요?",
        "3. 공고의 자격요건이 있으면 그 문장만 붙여 주세요.",
    ]
    first = (
        "비어 있는 지원 정보만 질문하겠습니다. 회사와 마감은 기록에 없어 만들지 않습니다.\n\n"
        + "\n".join(questions)
        + "\n\n알려 주시기 전에는 (미입력)으로 둡니다."
    )
    filled_company = record["company"] or "(미입력)"
    filled_deadline = record["deadline"] or "(미입력)"
    follow = (
        f"회사: {filled_company}\n"
        f"마감: {filled_deadline}\n"
        "자격요건: (미입력)"
    )
    organized = "\n".join(
        [
            "알려 주신 지원 정보만 정리했습니다.",
            "",
            f"- 회사: {filled_company}",
            f"- 직무: {_field(record['position'])}",
            f"- 상태: {_field(record['status'])}",
            f"- 마감: {filled_deadline}",
            "- 자격요건: (미입력)",
            f"- 연결 경험: {', '.join(record['linked']) if record['linked'] else '(미입력)'}",
        ]
    )
    return [
        {"role": "user", "content": f"{hidden}\n\n이 지원 기록을 정리해 주세요."},
        {"role": "assistant", "content": first},
        {"role": "user", "content": follow},
        {"role": "assistant", "content": organized},
    ]


def build_rows(
    cards: list[dict[str, Any]],
    applications: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if len(cards) < 10:
        raise ValueError(f"사용 가능한 경험 카드가 {len(cards)}개입니다. 최소 10개가 필요합니다.")
    records = applications if applications is not None else load_applications(ROOT / "datasets" / "applications")
    job_tasks = {"organize_posting", "match_experience", "missing_application"}
    if any(task in QUOTA for task in job_tasks) and not records:
        raise ValueError("채용·지원 학습 행을 만들 지원 기록 fixture가 없습니다.")
    rows: list[dict[str, Any]] = []
    index = 0
    for task, count in QUOTA.items():
        for _ in range(count):
            style = STYLES[index % len(STYLES)]
            question_type = QUESTIONS[index % len(QUESTIONS)]
            if task in job_tasks:
                record = records[index % len(records)]
                linked_id = record["linked"][0] if record["linked"] else record["id"]
                card = _card_by_id(cards, linked_id) or cards[index % len(cards)]
                if task == "organize_posting":
                    turns = _organize_posting_turns(record, plant=index % 3 == 0)
                elif task == "match_experience":
                    turns = _match_experience_turns(record, _card_by_id(cards, linked_id))
                else:
                    turns = _missing_application_turns(record)
                row = _row(
                    card,
                    task=task,
                    style=style,
                    question_type=question_type,
                    index=index,
                    turns=turns,
                    experience_id=linked_id,
                )
            else:
                card = cards[index % len(cards)]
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
    assign_card_splits(rows)
    from coach.behavior_eval import check_corpus

    corpus_errors = check_corpus(rows)
    if corpus_errors:
        raise ValueError("생성 묶음 검증 실패\n" + "\n".join(corpus_errors))
    return rows


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="경험 카드로 Jaso-Coach incoming 생성")
    parser.add_argument("--experiences", default=str(ROOT / "datasets" / "experiences"))
    parser.add_argument("--applications", default=str(ROOT / "datasets" / "applications"))
    parser.add_argument("--out", default=str(ROOT / "datasets" / "coach" / "incoming" / "from_experiences.jsonl"))
    args = parser.parse_args()
    try:
        rows = build_rows(load_cards(Path(args.experiences)), load_applications(Path(args.applications)))
    except ValueError as exc:
        print(exc)
        return 1
    write_rows(Path(args.out), rows)
    print(f"wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
