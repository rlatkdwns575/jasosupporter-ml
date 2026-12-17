"""RunPod 학습을 시작해도 되는지 행 수와 태스크 비율로 판단한다."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from coach.contract import LEGACY_TASK, TASKS

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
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


def load_mix(dataset_dir: Path, *, include_legacy: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """학습에 실제로 들어갈 train/val. legacy 포함 여부는 설정을 따른다."""
    train = read_jsonl(dataset_dir / "train.jsonl")
    val = read_jsonl(dataset_dir / "val.jsonl")
    if include_legacy:
        train = train + read_jsonl(dataset_dir / "legacy_train.jsonl")
        val = val + read_jsonl(dataset_dir / "legacy_val.jsonl")
    return train, val


def assess_rows(
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    *,
    min_train_rows: int,
    min_val_rows: int,
    min_behavior_ratio: float,
    allow_imbalanced: bool,
) -> dict[str, Any]:
    """게이트 결과. allow_imbalanced 여도 학습 행이 0이면 시작하지 않는다."""
    task_counts = Counter(str(row.get("task", "")) for row in train)
    behavior = sum(task_counts[task] for task in TASKS)
    ratio = (behavior / len(train)) if train else 0.0
    reasons: list[str] = []
    if not train:
        reasons.append("학습 행이 없습니다. coach/seeds.py 또는 datasets/coach/incoming 을 확인하세요.")
    elif not allow_imbalanced:
        if len(train) < min_train_rows:
            reasons.append(
                f"학습 행이 {len(train)}개입니다. 이 설정은 최소 {min_train_rows}개가 필요합니다."
            )
        if len(val) < min_val_rows:
            reasons.append(
                f"검증 행이 {len(val)}개입니다. 최소 {min_val_rows}개가 필요합니다."
            )
        if ratio + 1e-9 < min_behavior_ratio:
            reasons.append(
                f"행동 태스크 비율이 {ratio:.0%}입니다. 최소 {min_behavior_ratio:.0%}가 필요합니다. "
                f"{LEGACY_TASK} 비중이 높으면 include_legacy 를 끄거나 행동 데이터를 더 넣으세요."
            )
    return {
        "ready": not reasons,
        "train_rows": len(train),
        "val_rows": len(val),
        "behavior_rows": behavior,
        "behavior_ratio": round(ratio, 4),
        "task_counts": dict(task_counts),
        "reasons": reasons,
    }


def assess_config(cfg: dict[str, Any]) -> dict[str, Any]:
    dataset_dir = Path(cfg.get("dataset_dir", "datasets/coach"))
    if not dataset_dir.is_absolute():
        dataset_dir = ROOT / dataset_dir
    train, val = load_mix(dataset_dir, include_legacy=bool(cfg.get("include_legacy", False)))
    report = assess_rows(
        train,
        val,
        min_train_rows=int(cfg.get("min_train_rows", 200)),
        min_val_rows=int(cfg.get("min_val_rows", 20)),
        min_behavior_ratio=float(cfg.get("min_behavior_ratio", 0.35)),
        allow_imbalanced=bool(cfg.get("allow_imbalanced", False)),
    )
    report["dataset_dir"] = str(dataset_dir)
    report["include_legacy"] = bool(cfg.get("include_legacy", False))
    return report


def format_report(report: dict[str, Any]) -> str:
    lines = [
        f"ready: {report['ready']}",
        f"train_rows: {report['train_rows']}",
        f"val_rows: {report['val_rows']}",
        f"behavior_ratio: {report['behavior_ratio']:.0%}",
        f"task_counts: {report['task_counts']}",
    ]
    if report["reasons"]:
        lines.append("reasons:")
        lines.extend(f"- {reason}" for reason in report["reasons"])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Jaso-Coach RunPod 학습 게이트")
    parser.add_argument("--config", default=str(ROOT / "configs" / "jaso_coach_runpod.yaml"))
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    report = assess_config(cfg)
    print(format_report(report))
    return 0 if report["ready"] else 2


if __name__ == "__main__":
    sys.exit(main())
