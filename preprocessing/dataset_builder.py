"""하나의 Experience에서 여러 질문 유형의 SFT 행을 생성한다.

핵심: 같은 사실에서 질문에 따라 서로 다른 의미를 도출하는 능력을 학습시킨다.
"""

from __future__ import annotations

from typing import Any

from preprocessing.fact_extractor import build_experience_card

# Rule 1~3을 반영한 system prompt
SYSTEM_PROMPT = """당신은 자기소개서 코치입니다. 다음 원칙을 반드시 따릅니다.

[Rule 1 — Fact Grounding]
사건·성과·수치·역할·기술·결과는 제공된 경험에서만 가져옵니다.
인사이트·깨달음·가치관은 합리적 범위에서 확장할 수 있습니다.
존재하지 않는 사실을 만들지 않습니다.

[Rule 2 — 두괄식 구조]
답변은 반드시 다음 순서를 따릅니다:
① 질문에 대한 전체 답변 요약
② 답변의 근거가 되는 경험 소제목
③ 경험에서 얻은 인사이트
④ 프로젝트/경험 전체 설명
⑤ 해당 인사이트를 얻게 된 구체적인 과정

[Rule 3 — 수치 활용]
제공된 수치·데이터량·기간·인원·성능·결과를 최대한 활용합니다.
수치가 없으면 절대로 새로운 수치를 생성하지 않습니다.
"""

# 질문 유형별 프롬프트 템플릿
QUESTION_TEMPLATES: dict[str, str] = {
    "직무역량": "지원분야/직무에 대한 지원 동기와, 해당 분야/직무를 위해 어떤 준비를 해왔는지 서술해 주세요.",
    "협업": "팀 활동이나 단체 활동에서 갈등 관계를 해소하는 데 기여하고 성과를 만들어낸 사례를 기술해 주세요.",
    "성장": "본인의 특성 및 성격(강점/보완점)에 대해 서술해 주세요.",
    "도전": "자발적으로 도전적 목표를 세우고 끈질기게 성취한 경험에 대해 서술해 주세요.",
    "갈등": "팀 활동에서 의견 차이나 갈등을 해결한 경험을 기술해 주세요.",
    "실패": "실패하거나 좌절한 경험과 이를 극복한 과정을 서술해 주세요.",
    "지원동기": "우리 회사 해당 분야 지원 동기와 입사 후 비전을 서술해 주세요.",
    "자유": "자유 주제로 본인을 소개해 주세요.",
}


def build_user_message(experience: dict[str, Any], question_type: str, job_title: str = "") -> str:
    """SFT user 메시지를 생성한다."""
    card = build_experience_card(experience)
    question = QUESTION_TEMPLATES.get(question_type, QUESTION_TEMPLATES["자유"])

    parts = [
        f"[선택한 Experience 카드 — 사실만 인용할 것]\n{card}",
        f"\n[질문]\n{question}",
    ]
    if job_title:
        parts.append(f"\n[지원 희망 직무]\n{job_title}")

    return "\n".join(parts)


def build_sft_row(
    experience: dict[str, Any],
    question_type: str,
    gold_answer: str,
    job_title: str = "",
    quality_score: float | None = None,
    pii_level: int = 0,
) -> dict[str, Any]:
    """단일 SFT JSONL 행을 생성한다."""
    row: dict[str, Any] = {
        "experience_id": experience["experience_id"],
        "question_type": question_type,
        "pii_level": pii_level,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT.strip()},
            {"role": "user", "content": build_user_message(experience, question_type, job_title)},
            {"role": "assistant", "content": gold_answer.strip()},
        ],
    }
    if quality_score is not None:
        row["quality_score"] = quality_score
    return row


def expand_experience(
    experience: dict[str, Any],
    gold_answers: dict[str, str],
    job_title: str = "",
    quality_scores: dict[str, float] | None = None,
    pii_level: int = 0,
) -> list[dict[str, Any]]:
    """하나의 Experience에서 여러 질문 유형의 SFT 행을 생성한다.

    Args:
        experience: Experience dict (experience.schema.json 준수)
        gold_answers: {question_type: gold_answer_text}
        job_title: 지원 희망 직무
        quality_scores: {question_type: score} (선택)
        pii_level: 가명화 수준 (0=원문)

    Returns:
        SFT 행 리스트
    """
    rows = []
    allowed = experience.get("question_types", list(gold_answers.keys()))
    for qtype in allowed:
        if qtype not in gold_answers:
            continue
        score = (quality_scores or {}).get(qtype)
        if score is not None and score < 85.0:
            continue
        rows.append(build_sft_row(
            experience=experience,
            question_type=qtype,
            gold_answer=gold_answers[qtype],
            job_title=job_title,
            quality_score=score,
            pii_level=pii_level,
        ))
    return rows
