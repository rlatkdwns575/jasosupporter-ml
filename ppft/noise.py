"""Calibrated noise injection (DP-inspired).

Embedding에 노이즈를 주입하여 원문 복원을 어렵게 만든다.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CalibratedNoise(nn.Module):
    """Embedding에 calibrated Gaussian noise를 주입한다.

    Args:
        scale: noise 표준편차 스케일
        clip_norm: embedding을 먼저 clip한 후 noise 주입
    """

    def __init__(self, scale: float = 0.1, clip_norm: float = 1.0):
        super().__init__()
        self.scale = scale
        self.clip_norm = clip_norm

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Noise 주입.

        Args:
            embeddings: (batch, k, hidden)

        Returns:
            noisy embeddings: same shape
        """
        if not self.training or self.scale <= 0:
            return embeddings

        # Clip per-sample norm
        norms = embeddings.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        scale_factor = torch.clamp(self.clip_norm / norms, max=1.0)
        clipped = embeddings * scale_factor

        # Gaussian noise
        noise = torch.randn_like(clipped) * self.scale
        return clipped + noise
