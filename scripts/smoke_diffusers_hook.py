"""Smoke test optional Diffusers hook API (uses a duck-typed fake UNet)."""

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class TinyMidBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.out_channels = dim
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DuckUNet(nn.Module):
    """Minimal UNet-shaped object for hook installation tests."""

    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.mid_block = TinyMidBlock(dim)


def main() -> None:
    from motion_adapter.diffusers_hooks import DiffusersUNetMotionHook
    from motion_adapter.integration import AdapterConfig

    cfg = AdapterConfig(
        feature_dim=6,
        track_embed_dim=128,
        latent_dim=128,
        num_heads=4,
        num_encoder_layers=2,
        dropout=0.1,
        condition_dropout=0.1,
    )

    unet = DuckUNet(dim=cfg.latent_dim)
    hook = DiffusersUNetMotionHook(unet=unet, cfg=cfg, inject_block_ids=("mid_block",))

    from motion_adapter.context import condition_context

    tracks = torch.rand(2, 16, 2, cfg.feature_dim)
    cond = hook.encode_condition(tracks)

    hidden = torch.randn(2, 8, cfg.latent_dim)
    with condition_context(cond):
        out = unet.mid_block(hidden)

    trainable = sum(p.numel() for p in hook.trainable_parameters())
    print("Diffusers hook smoke test passed.")
    print(f"Output shape: {tuple(out.shape)}")
    print(f"Trainable params: {trainable}")


if __name__ == "__main__":
    main()
