"""QLoRA SFT for JasoSupporter (Qwen3-1.7B baseline).

사용:
  cd jasosupporter-ml
  python -m sft.train_qlora
  python -m sft.train_qlora --config configs/qlora_baseline.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "qlora_baseline.yaml"


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_model(cfg: dict):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_model = cfg["base_model"]
    lora_cfg = cfg["lora"]
    quant_cfg = cfg.get("quantization", {})

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict = {"trust_remote_code": True}
    use_4bit = False
    cuda = torch.cuda.is_available()

    if quant_cfg.get("bits") == 4 and cuda:
        try:
            from transformers import BitsAndBytesConfig
            import bitsandbytes  # noqa: F401

            compute_dtype = getattr(torch, quant_cfg.get("compute_dtype", "bfloat16"), torch.bfloat16)
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=quant_cfg.get("type", "nf4"),
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=quant_cfg.get("double_quant", True),
            )
            model_kwargs["device_map"] = "auto"
            use_4bit = True
            print("Using 4-bit QLoRA (bitsandbytes).")
        except ImportError:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model_kwargs["torch_dtype"] = dtype
            model_kwargs["device_map"] = "auto"
            print(f"bitsandbytes 없음 — {dtype} LoRA로 학습합니다.")
    elif cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model_kwargs["torch_dtype"] = dtype
        model_kwargs["device_map"] = "auto"
        print(f"CUDA LoRA ({dtype}).")
    else:
        # Windows/CPU: 소량 SFT 스모크용. 느림.
        model_kwargs["torch_dtype"] = torch.float32
        print("CUDA 없음 — CPU float32 LoRA로 학습합니다 (소량 데이터 전제).")

    model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)

    lora = LoraConfig(
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("alpha", 32),
        lora_dropout=lora_cfg.get("dropout", 0.05),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=lora_cfg.get("target_modules", [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]),
    )
    model = get_peft_model(model, lora)
    if use_4bit:
        model.print_trainable_parameters()
    return model, tokenizer


def main() -> int:
    parser = argparse.ArgumentParser(description="QLoRA SFT for JasoSupporter")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML config path")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max training steps")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_cfg = cfg.get("training", {})

    try:
        import torch
        from datasets import load_dataset
        from trl import SFTConfig, SFTTrainer
    except ImportError as e:
        print(f"학습 패키지 누락: {e}\npip install -r requirements.txt")
        return 1

    dataset_path = Path(cfg.get("dataset", "datasets/sft/train.jsonl"))
    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        return 1

    output_dir = Path(cfg.get("output_dir", "outputs/qlora-baseline"))
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = _load_model(cfg)
    if model is None:
        return 1

    dataset = load_dataset("json", data_files=str(dataset_path), split="train")

    def format_row(row: dict) -> dict:
        messages = row["messages"]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return {"text": text}

    dataset = dataset.map(format_row)

    sft_kwargs = {
        "output_dir": str(output_dir),
        "num_train_epochs": train_cfg.get("epochs", 3),
        "per_device_train_batch_size": train_cfg.get("batch_size", 1),
        "gradient_accumulation_steps": train_cfg.get("gradient_accumulation", 8),
        "learning_rate": train_cfg.get("learning_rate", 2e-4),
        "logging_steps": train_cfg.get("logging_steps", 5),
        "save_strategy": train_cfg.get("save_strategy", "epoch"),
        "max_length": train_cfg.get("max_seq_length", 2048),
        "bf16": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "fp16": torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        "report_to": "none",
        "dataset_text_field": "text",
        "optim": "adamw_torch" if not torch.cuda.is_available() else "adamw_torch_fused",
        "use_cpu": not torch.cuda.is_available(),
    }
    if args.max_steps is not None:
        sft_kwargs["max_steps"] = args.max_steps
        sft_kwargs["save_strategy"] = "steps"
        sft_kwargs["save_steps"] = max(1, args.max_steps)
    training_args = SFTConfig(**sft_kwargs)

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Adapter saved to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
