"""PPFT 추론 파이프라인.

사용:
  from ppft.inference import PPFTInference

  ppft = PPFTInference("outputs/ppft-stage2")
  result = ppft.generate(experience_text="...", instruction="...")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ppft.model import PPFTConfig, PPFTModel


class PPFTInference:
    """학습된 PPFT 모델로 추론한다."""

    def __init__(self, checkpoint_dir: str | Path, device: str = "auto"):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = device
        self.model: PPFTModel | None = None
        self._load()

    def _load(self) -> None:
        """Checkpoint에서 모델을 로드한다."""
        # Stage 2 checkpoint 우선, 없으면 Stage 1
        stage2_path = self.checkpoint_dir / "ppft_stage2.pt"
        stage1_path = self.checkpoint_dir / "ppft_stage1.pt"

        if stage2_path.exists():
            checkpoint = torch.load(stage2_path, map_location="cpu", weights_only=False)
        elif stage1_path.exists():
            checkpoint = torch.load(stage1_path, map_location="cpu", weights_only=False)
        else:
            raise FileNotFoundError(f"No PPFT checkpoint found in {self.checkpoint_dir}")

        saved_cfg = checkpoint.get("config", {})
        ppft_cfg = PPFTConfig(**{k: v for k, v in saved_cfg.items() if k in PPFTConfig.__dataclass_fields__})

        # Inference에서는 noise 비활성화
        ppft_cfg.noise_scale = 0.0

        self.model = PPFTModel(ppft_cfg)

        model_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if torch.cuda.is_available():
            model_kwargs["device_map"] = "auto"
            model_kwargs["torch_dtype"] = torch.bfloat16

        self.model.load_llm(model_kwargs)

        # Projection weights
        if checkpoint.get("projection") and self.model.projection is not None:
            self.model.projection.load_state_dict(checkpoint["projection"])

        # LoRA
        lora_dir = self.checkpoint_dir / "lora"
        if lora_dir.exists():
            from peft import PeftModel
            self.model.llm = PeftModel.from_pretrained(self.model.llm, str(lora_dir))

        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        experience_text: str,
        instruction: str = "",
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """Experience 텍스트에서 자소서를 생성한다.

        Args:
            experience_text: privacy-sensitive user experience (obfuscated via PPFT)
            instruction: system + question (non-sensitive, 직접 tokenize)
            max_new_tokens: 최대 생성 토큰 수
            temperature: sampling temperature
            top_p: nucleus sampling

        Returns:
            생성된 텍스트
        """
        assert self.model is not None

        # Obfuscated soft prompt
        soft_prompt = self.model.encode_prompt(experience_text)  # (1, k, llm_dim)

        # Instruction tokens
        if instruction:
            instr_ids = self.model.tokenizer(
                instruction,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).input_ids
            if torch.cuda.is_available():
                instr_ids = instr_ids.cuda()
            instr_emb = self.model.llm.get_input_embeddings()(instr_ids)
            inputs_embeds = torch.cat([soft_prompt, instr_emb], dim=1)
        else:
            inputs_embeds = soft_prompt

        # Generate
        outputs = self.model.llm.generate(
            inputs_embeds=inputs_embeds,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=temperature > 0,
        )

        return self.model.tokenizer.decode(outputs[0], skip_special_tokens=True)
