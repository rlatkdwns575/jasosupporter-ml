"""시드, incoming, 기존 SFT 를 datasets/coach 로 모은다.

  python -m coach.build_dataset
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from coach.contract import build_system
from coach.quality import conversation_defects
from coach.readiness import assess_rows
from coach.seeds import SEED_ROWS
from coach.validate import validate_row

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")


def assign_split(row: dict[str, Any]) -> str:
    """명시된 split 을 우선한다. 없으면 id 해시로 8:1:1."""
    named = row.get("split")
    if named in SPLITS:
        return str(named)
    digest = hashlib.md5(str(row.get("id", "")).encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 10
    if bucket == 0:
        return "val"
    if bucket == 1:
        return "test"
    return "train"


def materialize(row: dict[str, Any], *, source: str) -> dict[str, Any]:
    """turns 형식이면 시스템 프롬프트를 붙인다. messages 형식은 그대로 둔다."""
    if "turns" in row:
        messages = [{"role": "system", "content": build_system(row["mode"], row["style"])}]
        messages.extend(row["turns"])
    else:
        messages = row["messages"]
    kept = {
        "id": row["id"],
        "task": row["task"],
        "mode": row["mode"],
        "style": row["style"],
        "messages": messages,
        "source": row.get("source", source),
        "split": assign_split(row),
    }
    for key in ("experience_id", "question_type", "quality_score"):
        if row.get(key) is not None:
            kept[key] = row[key]
    return kept


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} JSON 오류: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} 객체여야 합니다.")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_incoming(incoming_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, str]] = []
    if not incoming_dir.exists():
        return kept, dropped
    for path in sorted(incoming_dir.glob("*.jsonl")):
        for row in read_jsonl(path):
            try:
                materialized = materialize(row, source="incoming")
            except (KeyError, ValueError) as exc:
                dropped.append({"id": str(row.get("id", "")), "reason": str(exc), "file": path.name})
                continue
            errors = validate_row(materialized, strict_system=True)
            if errors:
                dropped.append({"id": materialized["id"], "reason": "; ".join(errors), "file": path.name})
                continue
            kept.append(materialized)
    return kept, dropped


def load_legacy(sft_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], Counter[str], int]:
    """결함이 없는 기존 단일 턴만 legacy_draft 로 남긴다."""
    kept: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    reasons: Counter[str] = Counter()
    dropped_rows = 0
    for split in SPLITS:
        path = sft_dir / f"{split}.jsonl"
        if not path.exists():
            continue
        for index, row in enumerate(read_jsonl(path)):
            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) != 3:
                reasons["bad_structure"] += 1
                dropped_rows += 1
                continue
            defects = conversation_defects(messages)
            if defects:
                dropped_rows += 1
                for defect in defects:
                    reasons[defect] += 1
                continue
            legacy = {
                "id": f"legacy-{split}-{row.get('experience_id', 'na')}-{row.get('question_type', 'na')}-{index}",
                "task": "legacy_draft",
                "mode": "masterResume",
                "style": "balance",
                "messages": messages,
                "source": "sft",
                "split": split,
                "experience_id": row.get("experience_id"),
                "question_type": row.get("question_type"),
            }
            if row.get("quality_score") is not None:
                legacy["quality_score"] = row["quality_score"]
            errors = validate_row(legacy, strict_system=False)
            if errors:
                reasons["validate"] += 1
                dropped_rows += 1
                continue
            kept[split].append(legacy)
    return kept, reasons, dropped_rows


def build(
    *,
    out_dir: Path,
    incoming_dir: Path,
    sft_dir: Path,
    runpod_config: Path,
) -> dict[str, Any]:
    seeds = [materialize(row, source="seed") for row in SEED_ROWS]
    seed_errors = [f"{row['id']}: {', '.join(errors)}" for row in seeds if (errors := validate_row(row))]
    if seed_errors:
        raise ValueError("시드 검증 실패\n" + "\n".join(seed_errors))

    incoming, incoming_dropped = load_incoming(incoming_dir)
    behavior = seeds + incoming
    seen: set[str] = set()
    for row in behavior:
        if row["id"] in seen:
            raise ValueError(f"중복 id: {row['id']}")
        seen.add(row["id"])

    by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    for row in behavior:
        by_split[row["split"]].append(row)

    legacy, legacy_reasons, legacy_dropped = load_legacy(sft_dir)

    for split in SPLITS:
        write_jsonl(out_dir / f"{split}.jsonl", by_split[split])
        write_jsonl(out_dir / f"legacy_{split}.jsonl", legacy[split])

    with runpod_config.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    train_rows = list(by_split["train"])
    val_rows = list(by_split["val"])
    if cfg.get("include_legacy", False):
        train_rows += legacy["train"]
        val_rows += legacy["val"]
    report = assess_rows(
        train_rows,
        val_rows,
        min_train_rows=int(cfg.get("min_train_rows", 200)),
        min_val_rows=int(cfg.get("min_val_rows", 20)),
        min_behavior_ratio=float(cfg.get("min_behavior_ratio", 0.35)),
        allow_imbalanced=bool(cfg.get("allow_imbalanced", False)),
    )

    manifest = {
        "behavior": {split: len(by_split[split]) for split in SPLITS},
        "incoming_kept": len(incoming),
        "incoming_dropped": incoming_dropped,
        "legacy_kept": {split: len(legacy[split]) for split in SPLITS},
        "legacy_dropped_rows": legacy_dropped,
        "legacy_drop_reasons": dict(legacy_reasons),
        "runpod": report,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Jaso-Coach JSONL 빌드")
    parser.add_argument("--out", default=str(ROOT / "datasets" / "coach"))
    parser.add_argument("--incoming", default=str(ROOT / "datasets" / "coach" / "incoming"))
    parser.add_argument("--sft", default=str(ROOT / "datasets" / "sft"))
    parser.add_argument("--runpod-config", default=str(ROOT / "configs" / "jaso_coach_runpod.yaml"))
    args = parser.parse_args()
    try:
        manifest = build(
            out_dir=Path(args.out),
            incoming_dir=Path(args.incoming),
            sft_dir=Path(args.sft),
            runpod_config=Path(args.runpod_config),
        )
    except ValueError as exc:
        print(exc)
        return 1
    report = manifest["runpod"]
    print(
        "behavior "
        + ", ".join(f"{split}={manifest['behavior'][split]}" for split in SPLITS)
        + f" | incoming={manifest['incoming_kept']} | legacy_train={manifest['legacy_kept']['train']}"
    )
    print(f"runpod ready: {report['ready']}")
    for reason in report["reasons"]:
        print(f"- {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
