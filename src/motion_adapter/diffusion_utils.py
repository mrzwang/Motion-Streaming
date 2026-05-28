"""Lightweight diffusion helpers (no Diffusers required for smoke tests)."""

from __future__ import annotations

import torch


def add_noise_simple(
    latents: torch.Tensor,
    noise: torch.Tensor,
    timesteps: torch.Tensor,
    num_train_timesteps: int,
) -> torch.Tensor:
    """Linear noise blend for CPU smoke tests."""
    t = timesteps.float().view(-1, 1, 1, 1) / float(num_train_timesteps)
    return (1.0 - t) * latents + t * noise
