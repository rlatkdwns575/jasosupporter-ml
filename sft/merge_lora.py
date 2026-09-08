"""Merge PEFT LoRA adapter into base weights for local serving.

  python -m sft.merge_lora
  python -m sft.merge_lora --adapter outputs/qlora-baseline --out outputs/qlora-merged
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge QLoRA adapter into base model")
    parser.add_argument("--base", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--adapter", default=str(ROOT / "outputs" / "qlora-baseline"))
    parser.add_argument("--out", default=str(ROOT / "outputs" / "qlora-merged"))
    args = parser.parse_args()

    adapter = Path(args.adapter)
    if not (adapter / "adapter_config.json").exists():
        print(f"adapter not found: {adapter}")
        return 1

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        print(f"의존성 누락: {exc}")
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading base {args.base} …")
    # Prefer fp16 on disk (~3.5GB for 1.7B) to fit low free space.
    dtype = torch.float16
    device_map = "auto" if torch.cuda.is_available() else "cpu"
    base = AutoModelForCausalLM.from_pretrained(
        args.base,
        dtype=dtype,
        trust_remote_code=True,
        device_map=device_map if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
    )
    print(f"Loading adapter {adapter} …")
    model = PeftModel.from_pretrained(base, str(adapter))
    print("Merging …")
    model = model.merge_and_unload()
    model = model.to(dtype=torch.float16)
    print(f"Saving merged model → {out}")
    model.save_pretrained(str(out), safe_serialization=True, max_shard_size="2GB")
    tok = AutoTokenizer.from_pretrained(str(adapter), trust_remote_code=True)
    tok.save_pretrained(str(out))
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
