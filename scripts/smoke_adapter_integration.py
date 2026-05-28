import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from motion_adapter.integration import (  # noqa: E402
    AdapterConfig,
    MotionConditioner,
    attach_adapters_to_blocks,
    build_adapters,
)


class TinyBackboneBlock(nn.Module):
    """Tiny stand-in for one denoiser block in a video model."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    cfg = AdapterConfig(
        feature_dim=6,
        track_embed_dim=128,
        latent_dim=128,
        num_heads=4,
        num_encoder_layers=2,
        dropout=0.1,
        condition_dropout=0.1,
    )

    blocks = nn.ModuleList([TinyBackboneBlock(latent_dim=cfg.latent_dim) for _ in range(3)])
    adapters = build_adapters(cfg, num_blocks=len(blocks))
    wrapped_blocks = attach_adapters_to_blocks(blocks, adapters)

    conditioner = MotionConditioner(cfg)
    conditioner.train()

    batch_size = 2
    seq_len = 8
    timesteps = 16
    max_objects = 2
    tracks = torch.rand(batch_size, timesteps, max_objects, cfg.feature_dim)
    cond_tokens = conditioner(tracks)

    hidden = torch.randn(batch_size, seq_len, cfg.latent_dim)
    for block in wrapped_blocks:
        hidden = block(hidden, cond_tokens)

    print("Integration smoke test passed.")
    print(f"Output shape: {tuple(hidden.shape)}")


if __name__ == "__main__":
    main()
