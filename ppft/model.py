"""PPFT + Qwen LoRA 통합 모델.

전체 파이프라인:
    Prompt → Encoder → Token Embeddings → k-Pooling → Noise → Projection → Qwen + LoRA
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from ppft.encoder import PPFTEncoder
from ppft.noise import CalibratedNoise
from ppft.pooling import TopKPooling
from ppft.projection import EmbeddingProjection


@dataclass
class PPFTConfig:
    encoder_model: str = "intfloat/multilingual-e5-small"
    base_model: str = "Qwen/Qwen3-1.7B"
    pooling_k: int = 64
    noise_scale: float = 0.1
    noise_clip_norm: float = 1.0
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05


class PPFTModel(nn.Module):
    """PPFT 전체 모델.

    Encoder → Pooling → Noise → Projection → Qwen soft prompt prefix + LoRA.
    """

    def __init__(self, config: PPFTConfig):
        super().__init__()
        self.config = config

        # Encoder (Stage 1에서 학습, Stage 2에서 freeze)
        self.encoder = PPFTEncoder(config.encoder_model)

        # Pooling
        self.pooling = TopKPooling(k=config.pooling_k)

        # Noise (Stage 2에서 활성화)
        self.noise = CalibratedNoise(
            scale=config.noise_scale,
            clip_norm=config.noise_clip_norm,
        )

        # Projection: encoder dim → Qwen embed dim
        # LLM dim은 모델 로드 후 설정
        self.projection: EmbeddingProjection | None = None

        # Qwen + LoRA (별도 로드)
        self.llm: nn.Module | None = None
        self.tokenizer: Any = None

    def load_llm(self, model_kwargs: dict | None = None) -> None:
        """Qwen 모델 + LoRA를 로드한다."""
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cfg = self.config
        kwargs = model_kwargs or {"trust_remote_code": True, "device_map": "auto"}

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.llm = AutoModelForCausalLM.from_pretrained(cfg.base_model, **kwargs)
        llm_dim = self.llm.config.hidden_size

        # Projection 초기화
        self.projection = EmbeddingProjection(self.encoder.hidden_size, llm_dim)

        # LoRA 적용
        lora = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.llm = get_peft_model(self.llm, lora)

    def encode_prompt(self, text: str) -> torch.Tensor:
        """Raw text → obfuscated soft prompt embeddings.

        Returns:
            (1, k, llm_dim) — Qwen의 input embedding space에 있는 soft prompt
        """
        assert self.projection is not None, "call load_llm() first"

        enc_out = self.encoder(text)
        pooled = self.pooling(enc_out["token_embeddings"], enc_out["attention_mask"])
        noisy = self.noise(pooled)
        projected = self.projection(noisy)
        return projected

    def forward(
        self,
        prompt_text: str,
        instruction_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """PPFT forward pass.

        Args:
            prompt_text: 사용자 경험 텍스트 (privacy-sensitive)
            instruction_ids: system + question token IDs (non-sensitive)
            labels: target token IDs for loss

        Returns:
            {"loss": ..., "logits": ...}
        """
        assert self.llm is not None, "call load_llm() first"

        # Privacy-sensitive part → obfuscated embedding
        soft_prompt = self.encode_prompt(prompt_text)  # (1, k, llm_dim)

        # Non-sensitive part → normal token embedding
        if instruction_ids is not None:
            with torch.no_grad():
                embed_layer = self.llm.get_input_embeddings()
                instruction_emb = embed_layer(instruction_ids)  # (1, instr_len, llm_dim)

            # Concatenate: [soft_prompt | instruction_embedding]
            inputs_embeds = torch.cat([soft_prompt, instruction_emb], dim=1)
        else:
            inputs_embeds = soft_prompt

        # Forward through Qwen + LoRA
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            labels=labels,
        )

        return {"loss": outputs.loss, "logits": outputs.logits}

    def freeze_encoder(self) -> None:
        """Stage 2: encoder를 freeze한다."""
        for param in self.encoder.parameters():
            param.requires_grad = False

    def freeze_llm_base(self) -> None:
        """Qwen base weights를 freeze (LoRA만 학습)."""
        if self.llm is None:
            return
        for name, param in self.llm.named_parameters():
            if "lora" not in name.lower():
                param.requires_grad = False

    def trainable_summary(self) -> dict[str, int]:
        """학습 가능한 파라미터 수를 모듈별로 반환한다."""
        summary = {}
        for module_name, module in [
            ("encoder", self.encoder),
            ("pooling", self.pooling),
            ("noise", self.noise),
            ("projection", self.projection),
            ("llm", self.llm),
        ]:
            if module is None:
                summary[module_name] = 0
                continue
            summary[module_name] = sum(p.numel() for p in module.parameters() if p.requires_grad)
        summary["total"] = sum(summary.values())
        return summary
