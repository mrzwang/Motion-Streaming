from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn

from motion_adapter.context import get_condition_tokens
from motion_adapter.modules import CrossAttentionAdapter, TrackEncoder


@dataclass
class AdapterConfig:
    """Configuration for attaching motion conditioning adapters."""

    feature_dim: int
    track_embed_dim: int
    latent_dim: int
    num_heads: int
    num_encoder_layers: int
    dropout: float
    condition_dropout: float = 0.1


class MotionConditioner(nn.Module):
    """
    Encodes track tensors and applies condition dropout.

    Condition dropout is a simple classifier-free guidance style trick:
    some minibatches get zeroed condition so the model can handle missing tracks.
    """

    def __init__(self, cfg: AdapterConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.track_encoder = TrackEncoder(
            feature_dim=cfg.feature_dim,
            embed_dim=cfg.track_embed_dim,
            num_encoder_layers=cfg.num_encoder_layers,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
        )

    def forward(self, tracks: torch.Tensor, force_drop: bool = False) -> torch.Tensor:
        tokens = self.track_encoder(tracks)
        if force_drop:
            return torch.zeros_like(tokens)
        if self.training and self.cfg.condition_dropout > 0.0:
            keep_mask = (torch.rand(tokens.shape[0], 1, 1, device=tokens.device) > self.cfg.condition_dropout).float()
            tokens = tokens * keep_mask
        return tokens


class AdapterInjectedBlock(nn.Module):
    """
    Wraps a backbone block and injects conditioning via cross-attention.

    Expected hidden state shape: [B, S, D]
    """

    def __init__(self, base_block: nn.Module, adapter: CrossAttentionAdapter) -> None:
        super().__init__()
        self.base_block = base_block
        self.adapter = adapter

    def forward(
        self,
        hidden_states: torch.Tensor,
        cond_tokens: torch.Tensor | None = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        x = self.base_block(hidden_states, *args, **kwargs)
        tokens = cond_tokens if cond_tokens is not None else get_condition_tokens()
        if tokens is not None:
            x = self.adapter(x, tokens)
        return x


def build_adapters(cfg: AdapterConfig, num_blocks: int) -> nn.ModuleList:
    return nn.ModuleList(
        [
            CrossAttentionAdapter(
                latent_dim=cfg.latent_dim,
                cond_dim=cfg.track_embed_dim,
                num_heads=cfg.num_heads,
                dropout=cfg.dropout,
            )
            for _ in range(num_blocks)
        ]
    )


def attach_adapters_to_blocks(
    blocks: Iterable[nn.Module],
    adapters: Iterable[CrossAttentionAdapter],
) -> nn.ModuleList:
    wrapped = [AdapterInjectedBlock(base_block=b, adapter=a) for b, a in zip(blocks, adapters)]
    return nn.ModuleList(wrapped)

