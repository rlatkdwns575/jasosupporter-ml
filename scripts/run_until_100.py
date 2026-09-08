"""Keep running goldgen --continue until accepted SFT rows >= target."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SFT = ROOT / "datasets" / "sft" / "all.jsonl"
TARGET = 100
BATCH = 8  # personas per runner invocation
PY = sys.executable


def accepted_count() -> int:
    if not SFT.exists():
        return 0
    return sum(1 for line in SFT.read_text(encoding="utf-8").splitlines() if line.strip())


def main() -> int:
    target = int(sys.argv[1]) if len(sys.argv) > 1 else TARGET
    batch = int(sys.argv[2]) if len(sys.argv) > 2 else BATCH
    round_n = 0
    while True:
        n = accepted_count()
        print(f"\n=== loop check accepted={n}/{target} ===", flush=True)
        if n >= target:
            print(f"DONE: accepted={n} >= {target}", flush=True)
            return 0
        round_n += 1
        need = target - n
        # Rough: ~1–2 accept/persona historically; overshoot a bit
        n_personas = max(batch, min(12, need + 2))
        print(f"=== round {round_n}: --continue --n-personas {n_personas} ===", flush=True)
        t0 = time.time()
        proc = subprocess.run(
            [
                PY,
                "-m",
                "goldgen.runner",
                "--config",
                "configs/goldgen.yaml",
                "--continue",
                "--n-personas",
                str(n_personas),
            ],
            cwd=str(ROOT),
        )
        elapsed = time.time() - t0
        after = accepted_count()
        gained = after - n
        print(
            f"=== round {round_n} exit={proc.returncode} "
            f"+{gained} accepted now={after} elapsed={elapsed/60:.1f}m ===",
            flush=True,
        )
        if proc.returncode != 0 and gained == 0:
            print("Runner failed with no progress; backing off 30s", flush=True)
            time.sleep(30)
        if gained == 0 and proc.returncode == 0:
            # All personas skipped — still advance via --continue (max PER bumps)
            print("Zero gain this round; continuing next batch", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
