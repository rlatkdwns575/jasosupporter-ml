"""k-Pooling: token embeddings에서 top-k를 선택하여 정보를 압축한다."""

from __future__ import annotations

import torch
import torch.nn as nn


class TopKPooling(nn.Module):
    """Token embedding에서 norm 기준 top-k를 선택한다.

    입력: (batch, seq_len, hidden)
    출력: (batch, k, hidden)
    """

    def __init__(self, k: int = 64):
        super().__init__()
        self.k = k

    def forward(
        self,
        token_embeddings: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Top-k token embeddings 선택.

        Args:
            token_embeddings: (batch, seq_len, hidden)
            attention_mask: (batch, seq_len), 1=valid, 0=padding

        Returns:
            (batch, min(k, valid_tokens), hidden)
        """
        if attention_mask is not None:
            # padding 위치에 -inf를 넣어 선택되지 않도록
            mask = attention_mask.unsqueeze(-1).float()
            token_embeddings = token_embeddings * mask + (1 - mask) * (-1e9)

        # L2 norm 기준
        norms = token_embeddings.norm(dim=-1)  # (batch, seq_len)

        k = min(self.k, norms.size(1))
        _, indices = norms.topk(k, dim=1)  # (batch, k)

        # Gather
        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, token_embeddings.size(-1))
        pooled = torch.gather(token_embeddings, 1, indices_expanded)  # (batch, k, hidden)

        return pooled
