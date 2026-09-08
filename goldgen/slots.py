"""Round-robin slots so jobs, metric density, and categories stay mixed."""

from __future__ import annotations

from dataclasses import dataclass

# PER_001–PER_026 (index 0–25) used this pool; kept for reference / replay.
LEGACY_JOBS = (
    "백엔드 개발",
    "데이터 분석",
    "UX 디자인",
    "생산관리",
    "서비스 기획",
    "영업",
    "연구개발",
    "공공행정",
)

# PER_027+ (index >= 26): new jobs only — no overlap with LEGACY_JOBS.
JOBS = (
    "프론트엔드 개발",
    "모바일 앱 개발",
    "QA/테스트",
    "정보보안",
    "DevOps/인프라",
    "데이터 엔지니어링",
    "AI/ML 엔지니어",
    "디지털 마케팅",
    "콘텐츠 기획",
    "HR/인사",
    "재무/회계",
    "고객성공(CS)",
    "물류/SCM",
    "품질관리(QC)",
    "법무/컴플라이언스",
    "게임 기획",
)

CONSTRAINTS = ("rich", "partial", "none")

CATEGORIES = ("campus", "external", "contest", "global", "other")

LEGACY_INDUSTRIES = (
    "IT 서비스",
    "제조",
    "유통",
    "금융",
    "공공",
    "헬스케어",
    "모빌리티",
    "교육",
)

# Broader industries for new personas (still fine for index < 26 replay if needed).
INDUSTRIES = (
    "이커머스",
    "게임",
    "미디어/콘텐츠",
    "물류",
    "에너지",
    "건설",
    "바이오",
    "통신",
    "농업/푸드테크",
    "여행/숙박",
    "보험",
    "반도체",
)

STAGES = ("신입", "부트캠프 수료", "인턴 경험", "경력 전환")

# Personas already on disk used LEGACY_* via the old 8-job cycle.
_NEW_JOB_START_INDEX = 26


@dataclass(frozen=True)
class PersonaSlot:
    target_job: str
    industry: str
    career_stage: str
    constraint: str  # rich | partial | none
    experience_budget: int
    categories: tuple[str, ...]


def slot_for_index(index: int, experiences_per_persona: int = 3) -> PersonaSlot:
    if index < _NEW_JOB_START_INDEX:
        job = LEGACY_JOBS[index % len(LEGACY_JOBS)]
        industry = LEGACY_INDUSTRIES[index % len(LEGACY_INDUSTRIES)]
    else:
        offset = index - _NEW_JOB_START_INDEX
        job = JOBS[offset % len(JOBS)]
        industry = INDUSTRIES[offset % len(INDUSTRIES)]
    stage = STAGES[index % len(STAGES)]
    constraint = CONSTRAINTS[index % len(CONSTRAINTS)]
    cats = tuple(
        CATEGORIES[(index + i) % len(CATEGORIES)]
        for i in range(experiences_per_persona)
    )
    return PersonaSlot(
        target_job=job,
        industry=industry,
        career_stage=stage,
        constraint=constraint,
        experience_budget=experiences_per_persona,
        categories=cats,
    )


def category_label(category: str) -> str:
    return {
        "campus": "교내 활동 (동아리·연구실·수업 프로젝트)",
        "external": "교외 활동 (인턴·부트캠프·외부 프로젝트)",
        "contest": "수상·공모전",
        "global": "글로벌 경험 (워홀·어학연수·교환)",
        "other": "기타 경험 (알바·군·개인)",
    }.get(category, category)
