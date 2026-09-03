"""Projection: encoder embedding space → Qwen embedding space."""

from __future__ import annotations

import torch
import torch.nn as nn


class EmbeddingProjection(nn.Module):
    """Linear projection from encoder dim to LLM embedding dim.

    Args:
        encoder_dim: encoder hidden size (예: 384 for e5-small)
        llm_dim: LLM embedding dim (예: 2048 for Qwen3-1.7B)
    """

    def __init__(self, encoder_dim: int, llm_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(encoder_dim, llm_dim),
            nn.GELU(),
            nn.LayerNorm(llm_dim),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, k, encoder_dim) → (batch, k, llm_dim)"""
        return self.proj(x)
