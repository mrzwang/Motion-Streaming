import torch
import torch.nn as nn


class TrackEncoder(nn.Module):
    """
    Encodes [B, T, N, F] tracks into [B, T*N, D] conditioning tokens.
    """

    def __init__(
        self,
        feature_dim: int,
        embed_dim: int,
        num_encoder_layers: int,
        num_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(feature_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_encoder_layers)

    def forward(self, tracks: torch.Tensor) -> torch.Tensor:
        bsz, timesteps, num_objects, feat = tracks.shape
        x = tracks.view(bsz, timesteps * num_objects, feat)
        x = self.input_proj(x)
        x = self.encoder(x)
        return x


class CrossAttentionAdapter(nn.Module):
    """
    Cross-attention block that injects track tokens into base latents.
    """

    def __init__(self, latent_dim: int, cond_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
            kdim=cond_dim,
            vdim=cond_dim,
        )
        self.norm = nn.LayerNorm(latent_dim)
        self.ff = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 4),
            nn.GELU(),
            nn.Linear(latent_dim * 4, latent_dim),
        )

    def _forward_tokens(self, latents: torch.Tensor, cond_tokens: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(
            query=latents, key=cond_tokens, value=cond_tokens, need_weights=False
        )
        x = self.norm(latents + attn_out)
        return x + self.ff(x)

    def forward(self, latents: torch.Tensor, cond_tokens: torch.Tensor) -> torch.Tensor:
        # UNet features are [B, C, H, W]; sequence adapters use [B, S, D].
        if latents.ndim == 4:
            bsz, channels, height, width = latents.shape
            seq = latents.permute(0, 2, 3, 1).reshape(bsz, height * width, channels)
            seq = self._forward_tokens(seq, cond_tokens)
            return seq.reshape(bsz, height, width, channels).permute(0, 3, 1, 2)
        return self._forward_tokens(latents, cond_tokens)


class ToyFrozenBackbone(nn.Module):
    """
    Minimal frozen backbone stand-in for a large video model.

    Input: [B, latent_dim] pseudo latent.
    Output: [B, latent_dim] hidden state.
    """

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MotionConditionedToyModel(nn.Module):
    """
    End-to-end toy model:
    frozen backbone -> adapter with track tokens -> regression head.
    """

    def __init__(
        self,
        feature_dim: int,
        track_embed_dim: int,
        latent_dim: int,
        num_heads: int,
        num_encoder_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.track_encoder = TrackEncoder(
            feature_dim=feature_dim,
            embed_dim=track_embed_dim,
            num_encoder_layers=num_encoder_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.backbone = ToyFrozenBackbone(latent_dim=latent_dim)
        self.adapter = CrossAttentionAdapter(
            latent_dim=latent_dim,
            cond_dim=track_embed_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.head = nn.Linear(latent_dim, latent_dim)

    def forward(self, base_latent: torch.Tensor, tracks: torch.Tensor) -> torch.Tensor:
        cond_tokens = self.track_encoder(tracks)
        hidden = self.backbone(base_latent).unsqueeze(1)
        adapted = self.adapter(hidden, cond_tokens).squeeze(1)
        return self.head(adapted)
