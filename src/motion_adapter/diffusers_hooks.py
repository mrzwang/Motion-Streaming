"""
Optional Diffusers integration for motion adapter injection.

Install optional deps: pip install -r requirements-diffusers.txt

This module does not import diffusers at package import time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Sequence

import torch
import torch.nn as nn

from motion_adapter.context import condition_context
from motion_adapter.integration import (
    AdapterConfig,
    AdapterInjectedBlock,
    MotionConditioner,
    build_adapters,
)

if TYPE_CHECKING:
    from diffusers.models.unets.unet_2d_condition import UNet2DConditionModel


def _require_diffusers():
    try:
        import diffusers  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "diffusers is required for this feature. "
            "Install with: pip install -r requirements-diffusers.txt"
        ) from exc


class DiffusersUNetMotionHook(nn.Module):
    """
    Wraps selected UNet down/mid/up blocks with motion cross-attention adapters.

    Only adapter + conditioner weights are intended for training; UNet stays frozen.
    """

    def __init__(
        self,
        unet: nn.Module,
        cfg: AdapterConfig,
        inject_block_ids: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.unet = unet
        self.conditioner = MotionConditioner(cfg)

        if inject_block_ids is None:
            inject_block_ids = ("mid_block",)

        self.inject_block_ids = tuple(inject_block_ids)
        self._adapters = nn.ModuleDict()
        self._wrapped: dict[str, nn.Module] = {}
        self._install_hooks()

        for p in self.unet.parameters():
            p.requires_grad = False

    def _latent_dim_for_block(self, block: nn.Module) -> int:
        # UNet blocks output channels vary; use last conv out_channels when possible.
        if hasattr(block, "out_channels"):
            return int(block.out_channels)
        if hasattr(block, "resnets") and len(block.resnets) > 0:
            return int(block.resnets[-1].out_channels)
        return self.cfg.latent_dim

    def _install_hooks(self) -> None:
        for block_id in self.inject_block_ids:
            if not hasattr(self.unet, block_id):
                raise ValueError(f"UNet has no attribute {block_id!r}")
            base = getattr(self.unet, block_id)
            latent_dim = self._latent_dim_for_block(base)
            adapter_cfg = AdapterConfig(
                feature_dim=self.cfg.feature_dim,
                track_embed_dim=self.cfg.track_embed_dim,
                latent_dim=latent_dim,
                num_heads=self.cfg.num_heads,
                num_encoder_layers=self.cfg.num_encoder_layers,
                dropout=self.cfg.dropout,
                condition_dropout=self.cfg.condition_dropout,
            )
            adapter = build_adapters(adapter_cfg, num_blocks=1)[0]
            wrapped = AdapterInjectedBlock(base_block=base, adapter=adapter)
            setattr(self.unet, block_id, wrapped)
            self._adapters[block_id] = adapter
            self._wrapped[block_id] = wrapped

    def encode_condition(self, tracks: torch.Tensor, force_drop: bool = False) -> torch.Tensor:
        return self.conditioner(tracks, force_drop=force_drop)

    def trainable_parameters(self) -> Iterable[torch.nn.Parameter]:
        for p in self.conditioner.parameters():
            if p.requires_grad:
                yield p
        for adapter in self._adapters.values():
            for p in adapter.parameters():
                if p.requires_grad:
                    yield p

    def forward_unet(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        tracks: torch.Tensor | None = None,
        cond_tokens: torch.Tensor | None = None,
        force_drop: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """
        Run UNet with motion tokens available to injected blocks via condition_context.
        """
        if cond_tokens is None:
            if tracks is None:
                tokens = None
            else:
                tokens = self.encode_condition(tracks, force_drop=force_drop)
        else:
            tokens = cond_tokens

        with condition_context(tokens):
            return self.unet(
                sample,
                timestep,
                encoder_hidden_states=encoder_hidden_states,
                **kwargs,
            ).sample


def load_hook_from_pretrained_unet(
    model_id: str,
    cfg: AdapterConfig,
    inject_block_ids: Sequence[str] | None = None,
    torch_dtype: torch.dtype | None = None,
) -> DiffusersUNetMotionHook:
    """Load a Hugging Face UNet and attach motion adapters (requires diffusers)."""
    _require_diffusers()
    from diffusers import UNet2DConditionModel

    unet = UNet2DConditionModel.from_pretrained(model_id, torch_dtype=torch_dtype)
    return DiffusersUNetMotionHook(unet=unet, cfg=cfg, inject_block_ids=inject_block_ids)
