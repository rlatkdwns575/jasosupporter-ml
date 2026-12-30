"""Merge PEFT LoRA adapter into base weights for local serving.

  python -m sft.merge_lora --adapter outputs/qlora-baseline --out outputs/qlora-merged

--base 를 생략하면 adapter_config.json 에 기록된 베이스를 쓴다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FALLBACK_BASE = "Qwen/Qwen3-1.7B"


def resolve_base(adapter: Path, override: str | None) -> str:
    recorded = None
    config_path = adapter / "adapter_config.json"
    if config_path.exists():
        recorded = json.loads(config_path.read_text(encoding="utf-8")).get("base_model_name_or_path")
    if override:
        if isinstance(recorded, str) and recorded and override != recorded:
            print(f"base override: {override} (adapter records {recorded})")
        return override
    if isinstance(recorded, str) and recorded:
        print(f"base from adapter: {recorded}")
        return recorded
    print(f"base fallback: {FALLBACK_BASE}")
    return FALLBACK_BASE


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge QLoRA adapter into base model")
    parser.add_argument("--base", default=None, help="생략하면 어댑터에 기록된 베이스")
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
        from transformers import AutoTokenizer
        from sft.train_coach import load_pretrained_model
    except ImportError as exc:
        print(f"의존성 누락: {exc}")
        return 1

    base_name = resolve_base(adapter, args.base)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading base {base_name} …")
    dtype = torch.float16
    load_kwargs: dict = {"trust_remote_code": True, "low_cpu_mem_usage": True}
    if torch.cuda.is_available():
        load_kwargs["device_map"] = "auto"
    try:
        base = load_pretrained_model(base_name, {"dtype": dtype, **load_kwargs})
    except TypeError:
        base = load_pretrained_model(base_name, {"torch_dtype": dtype, **load_kwargs})
    print(f"Loading adapter {adapter} …")
    model = PeftModel.from_pretrained(base, str(adapter))
    print("Merging …")
    model = model.merge_and_unload()
    model = model.to(dtype=torch.float16)
    print(f"Saving merged model → {out}")
    model.save_pretrained(str(out), safe_serialization=True, max_shard_size="2GB")
    tokenizer_source: str | Path = adapter if (adapter / "tokenizer_config.json").exists() else base_name
    tok = AutoTokenizer.from_pretrained(str(tokenizer_source), trust_remote_code=True)
    tok.save_pretrained(str(out))
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
