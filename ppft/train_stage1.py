"""PPFT Stage 1: Encoder-Qwen Representation Alignment.

목적: Qwen이 token ID가 아니라 외부 encoder representation을 이해하도록 한다.
학습: Encoder + Projection + LoRA (Qwen base freeze)
데이터: 공개 instruction 데이터 (개인 데이터 불필요)

사용:
  python -m ppft.train_stage1
  python -m ppft.train_stage1 --config configs/ppft_stage1.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ppft_stage1.yaml"


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> int:
    parser = argparse.ArgumentParser(description="PPFT Stage 1: Encoder-Qwen Alignment")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_cfg = cfg.get("training", {})

    try:
        import torch
        from datasets import load_dataset
    except ImportError as e:
        print(f"패키지 누락: {e}\npip install -r requirements.txt")
        return 1

    from ppft.model import PPFTConfig, PPFTModel

    # 모델 초기화
    ppft_cfg = PPFTConfig(
        encoder_model=cfg.get("encoder_model", "intfloat/multilingual-e5-small"),
        base_model=cfg.get("base_model", "Qwen/Qwen3-1.7B"),
        pooling_k=cfg.get("pooling", {}).get("k", 64),
        noise_scale=0.0,  # Stage 1: no noise
        lora_r=cfg.get("lora", {}).get("r", 16),
        lora_alpha=cfg.get("lora", {}).get("alpha", 32),
        lora_dropout=cfg.get("lora", {}).get("dropout", 0.05),
    )

    model = PPFTModel(ppft_cfg)

    # 4-bit quantization 시도
    model_kwargs = {"trust_remote_code": True}
    try:
        from transformers import BitsAndBytesConfig
        import bitsandbytes  # noqa: F401

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model_kwargs["device_map"] = "auto"
    except ImportError:
        if torch.cuda.is_available():
            model_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model_kwargs["device_map"] = "auto"

    model.load_llm(model_kwargs)
    model.freeze_llm_base()
    # Stage 1: encoder는 학습

    summary = model.trainable_summary()
    print(f"Trainable parameters: {summary}")

    output_dir = Path(cfg.get("output_dir", "outputs/ppft-stage1"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # 학습 데이터: SFT JSONL
    dataset_path = cfg.get("dataset", "datasets/sft/train.jsonl")
    if not Path(dataset_path).exists():
        print(f"Dataset not found: {dataset_path}")
        print("Stage 1은 공개 instruction 데이터로도 학습 가능합니다.")
        print("SFT 데이터가 없으면 먼저 Phase 2를 완료하세요.")
        return 1

    # Custom training loop
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=train_cfg.get("learning_rate", 1e-4),
    )

    epochs = train_cfg.get("epochs", 3)
    print(f"Starting Stage 1 training: {epochs} epochs")
    print(f"Output: {output_dir}")

    # 간이 학습 루프 (추후 Trainer로 교체 가능)
    import json

    with open(dataset_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for i, row in enumerate(rows):
            messages = row["messages"]
            user_text = messages[1]["content"]  # experience card
            assistant_text = messages[2]["content"]  # gold answer

            # Tokenize target
            target_ids = model.tokenizer(
                assistant_text,
                return_tensors="pt",
                max_length=train_cfg.get("max_seq_length", 2048),
                truncation=True,
            ).input_ids

            if torch.cuda.is_available():
                target_ids = target_ids.cuda()

            try:
                outputs = model(
                    prompt_text=user_text,
                    labels=target_ids,
                )
                loss = outputs["loss"]
                if loss is not None:
                    loss.backward()
                    total_loss += loss.item()

                    if (i + 1) % train_cfg.get("gradient_accumulation", 4) == 0:
                        optimizer.step()
                        optimizer.zero_grad()
            except Exception as e:
                print(f"Warning: batch {i} failed: {e}")
                optimizer.zero_grad()
                continue

        avg_loss = total_loss / max(len(rows), 1)
        print(f"Epoch {epoch + 1}/{epochs} — avg loss: {avg_loss:.4f}")

    # Save
    torch.save({
        "encoder": model.encoder.state_dict(),
        "projection": model.projection.state_dict() if model.projection else None,
        "config": ppft_cfg.__dict__,
    }, output_dir / "ppft_stage1.pt")

    if model.llm is not None:
        model.llm.save_pretrained(str(output_dir / "lora"))

    print(f"Stage 1 saved to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
