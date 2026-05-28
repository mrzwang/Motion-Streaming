"""Backbone adapter interface for plugging motion conditioning into video models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

import torch
import torch.nn as nn

from motion_adapter.integration import (
    AdapterConfig,
    MotionConditioner,
    attach_adapters_to_blocks,
    build_adapters,
)


class BaseBackboneAdapter(ABC):
    """
    Contract for a frozen backbone that accepts motion condition tokens.

    Real implementations wrap Diffusers UNets, AnimateDiff blocks, etc.
    """

    @abstractmethod
    def encode_condition(self, tracks: torch.Tensor, force_drop: bool = False) -> torch.Tensor:
        """tracks [B,T,N,F] -> cond_tokens [B, L, D_cond]"""

    @abstractmethod
    def forward_with_condition(
        self,
        hidden_states: torch.Tensor,
        tracks: torch.Tensor,
        force_drop: bool = False,
    ) -> torch.Tensor:
        """Run backbone blocks with motion injection."""

    @abstractmethod
    def trainable_parameters(self) -> Iterable[torch.nn.Parameter]:
        """Parameters to optimize (adapters + conditioner, not frozen backbone)."""


class StackedToyBackboneAdapter(BaseBackboneAdapter, nn.Module):
    """
    CPU-friendly reference implementation using tiny MLP blocks.

    Mirrors the integration smoke test but exposes the BaseBackboneAdapter API.
    """

    def __init__(self, cfg: AdapterConfig, num_blocks: int = 3, seq_len: int = 8) -> None:
        super().__init__()
        self.cfg = cfg
        self.seq_len = seq_len
        self.conditioner = MotionConditioner(cfg)

        blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(cfg.latent_dim, cfg.latent_dim),
                    nn.GELU(),
                    nn.Linear(cfg.latent_dim, cfg.latent_dim),
                )
                for _ in range(num_blocks)
            ]
        )
        for block in blocks:
            for p in block.parameters():
                p.requires_grad = False

        adapters = build_adapters(cfg, num_blocks=num_blocks)
        self.wrapped_blocks = attach_adapters_to_blocks(blocks, adapters)
        self.out_proj = nn.Linear(cfg.latent_dim, cfg.latent_dim)

    def encode_condition(self, tracks: torch.Tensor, force_drop: bool = False) -> torch.Tensor:
        return self.conditioner(tracks, force_drop=force_drop)

    def forward_with_condition(
        self,
        hidden_states: torch.Tensor,
        tracks: torch.Tensor,
        force_drop: bool = False,
    ) -> torch.Tensor:
        cond_tokens = self.encode_condition(tracks, force_drop=force_drop)
        x = hidden_states
        for block in self.wrapped_blocks:
            x = block(x, cond_tokens)
        return self.out_proj(x)

    def trainable_parameters(self) -> Iterable[torch.nn.Parameter]:
        for module in (self.conditioner, self.wrapped_blocks, self.out_proj):
            for p in module.parameters():
                if p.requires_grad:
                    yield p
