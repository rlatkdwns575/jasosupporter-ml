"""Experience ID 기준 train/val/test split.

같은 Experience에서 파생된 SFT 행은 반드시 같은 split에 들어간다.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


def split_by_experience(
    sft_rows: list[dict[str, Any]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Experience ID 기준으로 train/val/test split한다.

    Args:
        sft_rows: SFT 행 리스트 (experience_id 필드 필수)
        train_ratio: train 비율
        val_ratio: validation 비율 (test = 1 - train - val)
        seed: random seed

    Returns:
        {"train": [...], "val": [...], "test": [...]}
    """
    # Experience ID별 그룹핑
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in sft_rows:
        exp_id = row["experience_id"]
        groups.setdefault(exp_id, []).append(row)

    exp_ids = sorted(groups.keys())
    random.Random(seed).shuffle(exp_ids)

    n = len(exp_ids)
    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio)) if n > 2 else 0

    train_ids = exp_ids[:n_train]
    val_ids = exp_ids[n_train : n_train + n_val]
    test_ids = exp_ids[n_train + n_val :]

    result: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for eid in train_ids:
        result["train"].extend(groups[eid])
    for eid in val_ids:
        result["val"].extend(groups[eid])
    for eid in test_ids:
        result["test"].extend(groups[eid])

    return result


def write_splits(
    splits: dict[str, list[dict[str, Any]]],
    output_dir: str | Path,
) -> dict[str, int]:
    """Split 결과를 JSONL 파일로 저장한다.

    Returns:
        {split_name: row_count}
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, rows in splits.items():
        path = output_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[name] = len(rows)
    return counts


def main() -> None:
    """CLI: 단일 SFT JSONL → train/val/test split."""
    import argparse

    parser = argparse.ArgumentParser(description="Split SFT dataset by Experience ID")
    parser.add_argument("input", help="Input SFT JSONL file")
    parser.add_argument("--output-dir", default="datasets/sft", help="Output directory")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    splits = split_by_experience(rows, args.train_ratio, args.val_ratio, args.seed)
    counts = write_splits(splits, args.output_dir)
    for name, count in counts.items():
        print(f"{name}: {count} rows")


if __name__ == "__main__":
    main()
