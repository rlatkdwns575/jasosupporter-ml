"""Jaso-Coach QLoRA. assistant 본문만 학습한다.

게이트를 통과하기 전에는 모델을 내려받지 않는다.

  python -m sft.train_coach --config configs/jaso_coach_runpod.yaml
  python -m sft.train_coach --config configs/jaso_coach_smoke.yaml
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from coach.readiness import assess_config, format_report, load_mix
from sft.label_mask import encode_with_assistant_labels

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"설정이 객체가 아닙니다: {path}")
    return cfg


def render_chat(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Qwen3 thinking 블록을 끄고 chat template 을 렌더한다."""
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": False}
    signature = inspect.signature(tokenizer.apply_chat_template)
    accepts_thinking = "enable_thinking" in signature.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()
    )
    if accepts_thinking:
        try:
            return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except (TypeError, ValueError):
            pass
    return tokenizer.apply_chat_template(messages, **kwargs)


def tokenize_rows(
    tokenizer: Any,
    rows: list[dict[str, Any]],
    max_length: int,
) -> tuple[list[dict[str, list[int]]], list[str]]:
    encoded_rows: list[dict[str, list[int]]] = []
    skipped: list[str] = []
    for row in rows:
        row_id = str(row.get("id", ""))
        rendered = render_chat(tokenizer, row["messages"])
        encoded = encode_with_assistant_labels(tokenizer, rendered)
        if encoded is None:
            skipped.append(f"{row_id}: assistant 구간을 찾지 못했습니다.")
            continue
        if len(encoded["input_ids"]) > max_length:
            skipped.append(f"{row_id}: 길이 {len(encoded['input_ids'])} > {max_length}")
            continue
        encoded_rows.append(encoded)
    return encoded_rows, skipped


@dataclass
class PadCollator:
    pad_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        sequences: list[dict[str, list[int]]] = []
        for feature in features:
            item = {}
            for key in ("input_ids", "attention_mask", "labels"):
                value = feature[key]
                item[key] = value.tolist() if hasattr(value, "tolist") else list(value)
            sequences.append(item)
        width = max(len(item["input_ids"]) for item in sequences)
        if width % 8:
            width += 8 - (width % 8)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for item in sequences:
            pad = width - len(item["input_ids"])
            batch["input_ids"].append(item["input_ids"] + [self.pad_id] * pad)
            batch["attention_mask"].append(item["attention_mask"] + [0] * pad)
            batch["labels"].append(item["labels"] + [-100] * pad)
        return {key: torch.tensor(value) for key, value in batch.items()}


def load_pretrained_model(base_model: str, model_kwargs: dict[str, Any]):
    """Qwen3 CausalLM 과 Qwen3.8 ConditionalGeneration 을 같은 학습 경로로 연다."""
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
    architectures = [str(name) for name in (getattr(config, "architectures", None) or [])]
    needs_vl = any(
        "ConditionalGeneration" in name or "ImageTextToText" in name for name in architectures
    )
    if needs_vl:
        try:
            from transformers import AutoModelForImageTextToText
        except ImportError as exc:
            raise RuntimeError(
                "Qwen/Qwen3.8-27B 로드에는 transformers 5 가 필요합니다. "
                "RunPod에서는 pip install -r requirements-runpod.txt"
            ) from exc
        print(f"Loading {base_model} as ImageTextToText ({', '.join(architectures)}).")
        return AutoModelForImageTextToText.from_pretrained(base_model, **model_kwargs)
    return AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)


def _disable_cache(model: Any, pad_token_id: int | None) -> None:
    config = getattr(model, "config", None)
    if config is None:
        return
    if hasattr(config, "use_cache"):
        config.use_cache = False
    if pad_token_id is not None and hasattr(config, "pad_token_id"):
        config.pad_token_id = pad_token_id
    text_config = getattr(config, "text_config", None)
    if text_config is not None:
        if hasattr(text_config, "use_cache"):
            text_config.use_cache = False
        if pad_token_id is not None and hasattr(text_config, "pad_token_id"):
            text_config.pad_token_id = pad_token_id


def _load_model(cfg: dict[str, Any]):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer

    base_model = cfg["base_model"]
    lora_cfg = cfg["lora"]
    quant_cfg = cfg.get("quantization", {})
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("fast tokenizer 가 필요합니다. assistant 위치 계산에 offset 을 씁니다.")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs: dict[str, Any] = {"trust_remote_code": True, "low_cpu_mem_usage": True}
    cuda = torch.cuda.is_available()
    use_4bit = False
    if quant_cfg.get("bits") == 4 and cuda:
        try:
            import bitsandbytes  # noqa: F401
            from transformers import BitsAndBytesConfig

            compute_dtype = getattr(torch, quant_cfg.get("compute_dtype", "bfloat16"), torch.bfloat16)
            if compute_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                compute_dtype = torch.float16
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=quant_cfg.get("type", "nf4"),
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=quant_cfg.get("double_quant", True),
            )
            model_kwargs["device_map"] = {"": 0}
            use_4bit = True
            print("Using 4-bit QLoRA (bitsandbytes).")
        except ImportError:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model_kwargs["torch_dtype"] = dtype
            model_kwargs["device_map"] = {"": 0}
            print(f"bitsandbytes 없음 — {dtype} LoRA 로 학습합니다.")
    elif cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model_kwargs["torch_dtype"] = dtype
        model_kwargs["device_map"] = {"": 0}
        print(f"CUDA LoRA ({dtype}).")
    else:
        model_kwargs["torch_dtype"] = torch.float32
        print("CUDA 없음 — CPU float32 LoRA 입니다. 스모크만 짧게 실행하세요.")

    model = load_pretrained_model(base_model, model_kwargs)
    _disable_cache(model, tokenizer.pad_token_id)
    if use_4bit:
        model = prepare_model_for_kbit_training(model)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora = LoraConfig(
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("alpha", 32),
        lora_dropout=lora_cfg.get("dropout", 0.05),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=lora_cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model, tokenizer, use_4bit


def _optimizer_name(requested: str, use_4bit: bool) -> str:
    if requested == "paged_adamw_8bit":
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            print("bitsandbytes 없음 — optim 을 adamw_torch 로 바꿉니다.")
            return "adamw_torch"
        return requested
    if use_4bit and requested == "adamw_torch":
        return requested
    return requested


def main() -> int:
    parser = argparse.ArgumentParser(description="Jaso-Coach QLoRA")
    parser.add_argument("--config", default=str(ROOT / "configs" / "jaso_coach_runpod.yaml"))
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--allow-imbalanced",
        action="store_true",
        help="최소 행 수·행동 비율 게이트를 건너뜁니다. 스모크용입니다.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.allow_imbalanced:
        cfg["allow_imbalanced"] = True

    report = assess_config(cfg)
    print(format_report(report))
    if not report["ready"]:
        print("학습을 시작하지 않습니다. datasets/coach/incoming 에 행동 대화를 더한 뒤 다시 실행하세요.")
        return 2

    try:
        import torch
        from datasets import Dataset
        from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed
    except ImportError as exc:
        print(f"학습 패키지 누락: {exc}\nRunPod 이미지에서는 pip install -r requirements-runpod.txt")
        return 1

    train_cfg = cfg.get("training", {})
    set_seed(int(train_cfg.get("seed", 42)))
    dataset_dir = Path(report["dataset_dir"])
    train_rows, val_rows = load_mix(dataset_dir, include_legacy=bool(cfg.get("include_legacy", False)))
    model, tokenizer, use_4bit = _load_model(cfg)
    max_length = int(train_cfg.get("max_seq_length", 4096))
    train_encoded, train_skipped = tokenize_rows(tokenizer, train_rows, max_length)
    val_encoded, val_skipped = tokenize_rows(tokenizer, val_rows, max_length)
    for note in train_skipped + val_skipped:
        print(f"skip {note}")
    if not train_encoded:
        print("토큰화된 학습 행이 없습니다. chat template 의 assistant 헤더를 확인하세요.")
        return 1

    labeled = sum(1 for label in train_encoded[0]["labels"] if label != -100)
    total = len(train_encoded[0]["labels"])
    print(f"example0 labeled {labeled}/{total} tokens")

    output_dir = Path(cfg.get("output_dir", "outputs/jaso-coach"))
    output_dir.mkdir(parents=True, exist_ok=True)
    readiness_path = output_dir / "readiness.json"
    readiness_text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    readiness_path.write_text(readiness_text, encoding="utf-8")
    config_text = yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)
    (output_dir / "train_config.yaml").write_text(config_text, encoding="utf-8")

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    max_steps = args.max_steps if args.max_steps is not None else train_cfg.get("max_steps")
    eval_steps = int(train_cfg.get("eval_steps", 10))
    if max_steps is not None:
        eval_steps = max(1, min(eval_steps, int(max_steps)))
    do_eval = bool(val_encoded)
    optim = _optimizer_name(str(train_cfg.get("optim", "paged_adamw_8bit" if use_4bit else "adamw_torch")), use_4bit)

    ta_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": train_cfg.get("epochs", 2),
        "per_device_train_batch_size": train_cfg.get("batch_size", 1),
        "per_device_eval_batch_size": train_cfg.get("batch_size", 1),
        "gradient_accumulation_steps": train_cfg.get("gradient_accumulation", 16),
        "learning_rate": train_cfg.get("learning_rate", 1e-4),
        "weight_decay": train_cfg.get("weight_decay", 0.01),
        "lr_scheduler_type": train_cfg.get("lr_scheduler", "cosine"),
        "logging_steps": train_cfg.get("logging_steps", 5),
        "save_strategy": "steps" if do_eval else train_cfg.get("save_strategy", "epoch"),
        "save_steps": eval_steps,
        "save_total_limit": train_cfg.get("save_total_limit", 2),
        "bf16": bf16,
        "fp16": cuda and not bf16,
        "gradient_checkpointing": train_cfg.get("gradient_checkpointing", True),
        "optim": optim,
        "report_to": train_cfg.get("report_to", "none"),
        "seed": int(train_cfg.get("seed", 42)),
        "data_seed": int(train_cfg.get("seed", 42)),
        "dataloader_num_workers": 0,
        "dataloader_pin_memory": cuda,
        "remove_unused_columns": False,
    }
    if max_steps is not None:
        ta_kwargs["max_steps"] = int(max_steps)
    if do_eval:
        ta_kwargs["eval_strategy"] = "steps"
        ta_kwargs["eval_steps"] = eval_steps
        ta_kwargs["load_best_model_at_end"] = True
        ta_kwargs["metric_for_best_model"] = "eval_loss"
        ta_kwargs["greater_is_better"] = False
    else:
        ta_kwargs["eval_strategy"] = "no"

    accepted = inspect.signature(TrainingArguments.__init__).parameters
    warmup = float(train_cfg.get("warmup_ratio", 0.05))
    if "warmup_ratio" in accepted:
        ta_kwargs["warmup_ratio"] = warmup
    elif "warmup_steps" in accepted:
        # transformers 5: 1 미만이면 전체 step 대비 비율이다.
        ta_kwargs["warmup_steps"] = warmup
    unknown = sorted(set(ta_kwargs) - set(accepted))
    if unknown:
        print(f"이 transformers 가 모르는 TrainingArguments: {unknown}")
        return 1

    training_args = TrainingArguments(**ta_kwargs)
    callbacks = []
    if do_eval:
        patience = int(train_cfg.get("early_stopping_patience", 3))
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=patience))

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=Dataset.from_list(train_encoded),
        eval_dataset=Dataset.from_list(val_encoded) if do_eval else None,
        data_collator=PadCollator(tokenizer.pad_token_id),
        callbacks=callbacks,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Adapter saved to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
