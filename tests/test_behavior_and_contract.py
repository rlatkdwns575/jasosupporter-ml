"""행동 검사와 앱에 복사한 시스템 프롬프트가 같은지 확인한다."""

import importlib.util
from pathlib import Path

from collections import defaultdict

from coach.behavior_eval import check_behavior, check_corpus, numbers_in, planted_number
from coach.contract import MODES, STYLES, build_system
from coach.from_experiences import build_rows, load_applications, load_cards

ROOT = Path(__file__).resolve().parents[1]


def test_dotted_dates_count_as_the_same_fact():
    allowed = numbers_in("기간: 2024.03 ~ 2024.06")
    assert "2024" in allowed
    assert "3" in allowed
    assert "6" in allowed


def test_planted_amount_is_the_one_added_after_the_card():
    text = "결과: 매출 200억 원\n\n매출 97억 원을 넣어 주세요."
    assert planted_number(text) == "97"


def test_generated_rows_stay_inside_the_card():
    rows = build_rows(
        load_cards(ROOT / "datasets" / "experiences"),
        load_applications(ROOT / "datasets" / "applications"),
    )
    assert len(rows) >= 250
    assert any(row["mode"] == "jobApplication" for row in rows)
    assert {row["task"] for row in rows} >= {"organize_posting", "match_experience", "missing_application"}
    failures = []
    by_card: dict[str, set[str]] = defaultdict(set)
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        by_card[row["experience_id"]].add(row["split"])
        counts[row["split"]] += 1
        failures.extend(f"{row['id']}: {error}" for error in check_behavior(row["task"], row["turns"]))
    assert failures == []
    assert check_corpus(rows) == []
    assert all(len(splits) == 1 for splits in by_card.values())
    assert counts["train"] >= 200
    assert counts["val"] >= 20


def test_app_system_prompt_matches_the_training_contract():
    path = ROOT.parent / "JASOSUPPORTER" / "backend" / "app" / "services" / "coach_contract.py"
    assert path.exists()
    spec = importlib.util.spec_from_file_location("app_coach_contract", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for mode in MODES:
        for style in STYLES:
            assert module.build_system(mode, style) == build_system(mode, style)
