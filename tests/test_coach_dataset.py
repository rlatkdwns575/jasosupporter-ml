"""시드 계약, legacy 필터, RunPod 게이트."""

import json
from pathlib import Path

import yaml

from coach.build_dataset import build
from coach.contract import build_system
from coach.readiness import assess_rows
from coach.seeds import DRAFT_ESSAY, SEED_ROWS, SHORT_DRAFT, with_count
from coach.write_modelfiles import TAG_LINES, render_modelfile

ROOT = Path(__file__).resolve().parents[1]


def test_seed_lengths_and_system_contract():
    assert 500 <= len(DRAFT_ESSAY) <= 700
    assert 250 <= len(SHORT_DRAFT) <= 400
    draft = next(row for row in SEED_ROWS if row["id"] == "seed-draft-001")
    assert draft["turns"][-1]["content"].startswith(DRAFT_ESSAY)
    assert f"공백 포함 {len(DRAFT_ESSAY)}자" in draft["turns"][-1]["content"]
    short = next(row for row in SEED_ROWS if row["id"] == "seed-clarify-draft-001")
    assert short["turns"][-1]["content"] == with_count(SHORT_DRAFT, "알려 주신 사실만 사용했습니다.")
    clarify = next(row for row in SEED_ROWS if row["id"] == "seed-clarify-001")
    assert "초안을 쓰지 않겠습니다" in clarify["turns"][-1]["content"]
    refused = next(row for row in SEED_ROWS if row["id"] == "seed-refuse-001")
    assert "넣을 수 없습니다" in refused["turns"][-1]["content"]
    for row in SEED_ROWS:
        assert build_system(row["mode"], row["style"])


def test_runpod_config_keeps_the_data_gate():
    cfg = yaml.safe_load((ROOT / "configs" / "jaso_coach_runpod.yaml").read_text(encoding="utf-8"))
    assert cfg["base_model"] == "Qwen/Qwen3.8-27B"
    assert cfg["include_legacy"] is False
    assert cfg["allow_imbalanced"] is False
    assert cfg["min_train_rows"] >= 200
    assert cfg["min_val_rows"] >= 20
    assert cfg["min_behavior_ratio"] >= 0.35
    assert cfg["training"]["learning_rate"] <= 1.5e-4
    assert cfg["training"]["epochs"] <= 2


def test_gate_blocks_seed_only_and_allows_smoke_flag():
    train = [{"task": "draft"}] * 6
    val = [{"task": "revise"}] * 2
    blocked = assess_rows(
        train,
        val,
        min_train_rows=200,
        min_val_rows=20,
        min_behavior_ratio=0.35,
        allow_imbalanced=False,
    )
    assert blocked["ready"] is False
    opened = assess_rows(
        train,
        val,
        min_train_rows=200,
        min_val_rows=20,
        min_behavior_ratio=0.35,
        allow_imbalanced=True,
    )
    assert opened["ready"] is True
    empty = assess_rows([], [], min_train_rows=1, min_val_rows=0, min_behavior_ratio=0, allow_imbalanced=True)
    assert empty["ready"] is False


def test_build_keeps_clean_legacy_and_drops_broken_units(tmp_path: Path):
    sft = tmp_path / "sft"
    sft.mkdir()
    good = {
        "experience_id": "EXP_001",
        "question_type": "실행",
        "messages": [
            {"role": "system", "content": "기존 시스템"},
            {"role": "user", "content": "질문"},
            {"role": "assistant", "content": "화면에 적힌 사실만 짧게 정리했습니다. 없는 수치는 넣지 않습니다."},
        ],
    }
    broken = {
        "experience_id": "EXP_002",
        "question_type": "실행",
        "messages": [
            {"role": "system", "content": "기존 시스템"},
            {"role": "user", "content": "질문"},
            {"role": "assistant", "content": "효율이 15%% 올랐고 기간은 12개월월입니다. 팀 구성은 네 명이었습니다."},
        ],
    }
    card_broken = {
        "experience_id": "EXP_004",
        "question_type": "협업",
        "messages": [
            {"role": "system", "content": "기존 시스템"},
            {"role": "user", "content": "매출이 15%% 늘었다고 카드에 적혀 있습니다."},
            {"role": "assistant", "content": "카드에 적힌 사실을 존댓말로 짧게 정리했습니다. 없는 수상은 넣지 않습니다."},
        ],
    }
    repeated = (
        "같은 문단을 세 번 반복하면 학습 데이터에서 빼야 합니다. "
        "이 문단은 마흔 자를 넘기도록 일부러 길게 적었습니다.\n\n"
    )
    looped = {
        "experience_id": "EXP_003",
        "question_type": "성장",
        "messages": [
            {"role": "system", "content": "기존 시스템"},
            {"role": "user", "content": "질문"},
            {"role": "assistant", "content": repeated * 3},
        ],
    }
    with (sft / "train.jsonl").open("w", encoding="utf-8") as handle:
        for row in (good, broken, card_broken, looped):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    incoming = tmp_path / "incoming"
    incoming.mkdir()
    extra = {
        "id": "incoming-draft-001",
        "task": "draft",
        "mode": "masterResume",
        "style": "balance",
        "split": "train",
        "turns": [
            {"role": "user", "content": "카드에 있는 사실만으로 실행 문항 초안을 써 주세요."},
            {"role": "assistant", "content": "카드에 적힌 역할과 기간만 사용했습니다. 없는 매출은 (미입력)입니다."},
        ],
    }
    (incoming / "extra.jsonl").write_text(json.dumps(extra, ensure_ascii=False) + "\n", encoding="utf-8")
    bad = {"id": "incoming-bad", "task": "draft", "mode": "nope", "style": "balance", "turns": extra["turns"]}
    (incoming / "bad.jsonl").write_text(json.dumps(bad, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = build(
        out_dir=tmp_path / "coach",
        incoming_dir=incoming,
        sft_dir=sft,
        runpod_config=ROOT / "configs" / "jaso_coach_runpod.yaml",
    )
    assert manifest["legacy_kept"]["train"] == 1
    assert manifest["legacy_drop_reasons"]["broken_unit"] >= 1
    assert manifest["legacy_drop_reasons"]["repeated_block"] >= 1
    assert manifest["incoming_kept"] == 1
    assert len(manifest["incoming_dropped"]) == 1
    assert manifest["behavior"]["train"] == 7
    assert manifest["runpod"]["ready"] is False

    kept = json.loads((tmp_path / "coach" / "train.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert kept["messages"][0]["content"] == build_system("masterResume", "balance")
    assert kept["messages"][0]["role"] == "system"


def test_modelfile_lists_the_four_app_tags():
    text = render_modelfile("D:/models/jaso-coach.gguf", TAG_LINES["jaso-evidence"])
    assert "FROM D:/models/jaso-coach.gguf" in text
    assert "temperature 0.4" in text
    assert "(미입력)" in text
    assert set(TAG_LINES) == {"jaso-balance", "jaso-evidence", "jaso-insight", "jaso-scan"}
