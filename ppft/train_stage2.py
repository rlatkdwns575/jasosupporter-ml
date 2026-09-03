"""PPFT Stage 2: Domain Adaptation (자소서).

목적: 자소서 데이터로 privacy-preserving domain adaptation.
학습: Projection + LoRA (Encoder freeze, Noise 활성화)

사용:
  python -m ppft.train_stage2
  python -m ppft.train_stage2 --config configs/ppft_stage2.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ppft_stage2.yaml"


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> int:
    parser = argparse.ArgumentParser(description="PPFT Stage 2: Domain Adaptation")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_cfg = cfg.get("training", {})
    noise_cfg = cfg.get("noise", {})

    try:
        import torch
    except ImportError as e:
        print(f"패키지 누락: {e}")
        return 1

    from ppft.model import PPFTConfig, PPFTModel

    # Stage 1 checkpoint 로드
    stage1_dir = Path(cfg.get("stage1_checkpoint", "outputs/ppft-stage1"))
    stage1_path = stage1_dir / "ppft_stage1.pt"
    if not stage1_path.exists():
        print(f"Stage 1 checkpoint not found: {stage1_path}")
        print("먼저 python -m ppft.train_stage1을 실행하세요.")
        return 1

    checkpoint = torch.load(stage1_path, map_location="cpu", weights_only=False)
    saved_cfg = checkpoint.get("config", {})

    ppft_cfg = PPFTConfig(
        encoder_model=saved_cfg.get("encoder_model", cfg.get("encoder_model")),
        base_model=saved_cfg.get("base_model", cfg.get("base_model")),
        pooling_k=saved_cfg.get("pooling_k", cfg.get("pooling", {}).get("k", 64)),
        noise_scale=noise_cfg.get("scale", 0.1),
        noise_clip_norm=noise_cfg.get("clip_norm", 1.0),
        lora_r=cfg.get("lora", {}).get("r", 16),
        lora_alpha=cfg.get("lora", {}).get("alpha", 32),
        lora_dropout=cfg.get("lora", {}).get("dropout", 0.05),
    )

    model = PPFTModel(ppft_cfg)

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

    # Stage 1 weights 로드
    model.encoder.load_state_dict(checkpoint["encoder"])
    if checkpoint.get("projection") and model.projection is not None:
        model.projection.load_state_dict(checkpoint["projection"])

    # Stage 1 LoRA 로드
    lora_dir = stage1_dir / "lora"
    if lora_dir.exists():
        from peft import PeftModel
        model.llm = PeftModel.from_pretrained(model.llm, str(lora_dir))

    # Stage 2: Encoder freeze, Qwen base freeze
    model.freeze_encoder()
    model.freeze_llm_base()

    summary = model.trainable_summary()
    print(f"Stage 2 trainable parameters: {summary}")

    # Dataset
    dataset_path = cfg.get("dataset", "datasets/sft/train.jsonl")
    if not Path(dataset_path).exists():
        print(f"Dataset not found: {dataset_path}")
        return 1

    with open(dataset_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    output_dir = Path(cfg.get("output_dir", "outputs/ppft-stage2"))
    output_dir.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=train_cfg.get("learning_rate", 5e-5),
    )

    epochs = train_cfg.get("epochs", 5)
    print(f"Starting Stage 2 training: {epochs} epochs, noise_scale={ppft_cfg.noise_scale}")

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for i, row in enumerate(rows):
            messages = row["messages"]
            user_text = messages[1]["content"]
            assistant_text = messages[2]["content"]

            target_ids = model.tokenizer(
                assistant_text,
                return_tensors="pt",
                max_length=train_cfg.get("max_seq_length", 2048),
                truncation=True,
            ).input_ids

            if torch.cuda.is_available():
                target_ids = target_ids.cuda()

            try:
                outputs = model(prompt_text=user_text, labels=target_ids)
                loss = outputs["loss"]
                if loss is not None:
                    loss.backward()
                    total_loss += loss.item()

                    if (i + 1) % train_cfg.get("gradient_accumulation", 8) == 0:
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
        "projection": model.projection.state_dict() if model.projection else None,
        "noise_config": {"scale": ppft_cfg.noise_scale, "clip_norm": ppft_cfg.noise_clip_norm},
        "config": ppft_cfg.__dict__,
    }, output_dir / "ppft_stage2.pt")

    if model.llm is not None:
        model.llm.save_pretrained(str(output_dir / "lora"))

    print(f"Stage 2 saved to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
