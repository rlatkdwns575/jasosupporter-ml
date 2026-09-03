"""PPFT Client Encoder.

사용자 프롬프트를 sentence embedding으로 변환한다.
서버에 raw text 대신 obfuscated embedding을 전달하기 위한 첫 단계.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PPFTEncoder(nn.Module):
    """Sentence-level encoder wrapper.

    기본 모델: intfloat/multilingual-e5-small (384-dim)
    token-level embedding도 반환하여 k-pooling에 사용한다.
    """

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small"):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.model.config.hidden_size

    @torch.no_grad()
    def encode(self, text: str, max_length: int = 512) -> dict[str, torch.Tensor]:
        """텍스트 → token embeddings + attention mask.

        Returns:
            {
                "token_embeddings": (1, seq_len, hidden_size),
                "attention_mask": (1, seq_len),
                "sentence_embedding": (1, hidden_size),
            }
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
            padding=True,
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)

        token_emb = outputs.last_hidden_state  # (1, seq_len, hidden)
        mask = inputs["attention_mask"]  # (1, seq_len)

        # Mean pooling for sentence embedding
        expanded_mask = mask.unsqueeze(-1).expand(token_emb.size()).float()
        sentence_emb = (token_emb * expanded_mask).sum(1) / expanded_mask.sum(1)

        return {
            "token_embeddings": token_emb,
            "attention_mask": mask,
            "sentence_embedding": sentence_emb,
        }

    def forward(self, text: str, max_length: int = 512) -> dict[str, torch.Tensor]:
        """학습 시에는 gradient가 흐르도록 forward를 사용한다."""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
            padding=True,
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)

        token_emb = outputs.last_hidden_state
        mask = inputs["attention_mask"]
        expanded_mask = mask.unsqueeze(-1).expand(token_emb.size()).float()
        sentence_emb = (token_emb * expanded_mask).sum(1) / expanded_mask.sum(1)

        return {
            "token_embeddings": token_emb,
            "attention_mask": mask,
            "sentence_embedding": sentence_emb,
        }
