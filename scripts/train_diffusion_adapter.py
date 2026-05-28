"""
Train motion adapters with a diffusion (noise prediction) objective.

CPU smoke (no model download):
  python scripts/prepare_track_dataset.py --out data/tracks_toy
  python scripts/prepare_smoke_frames.py
  python scripts/train_diffusion_adapter.py --config configs/diffusion_smoke.yaml

GPU + Diffusers (real SD1.5):
  pip install -r requirements-diffusers.txt
  python scripts/extract_tracks_from_video.py --video clip.mp4 --frames-dir data/frames
  python scripts/train_diffusion_adapter.py --config configs/diffusion.yaml
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from motion_adapter.checkpointing import save_adapter_checkpoint  # noqa: E402
from motion_adapter.diffusion_config import load_diffusion_config  # noqa: E402
from motion_adapter.diffusers_hooks import DiffusersUNetMotionHook  # noqa: E402
from motion_adapter.image_data import ImageTrackDataset  # noqa: E402
from motion_adapter.diffusion_utils import add_noise_simple  # noqa: E402
from motion_adapter.integration import AdapterConfig  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate_image_tracks(batch):
    images = torch.stack([b.image for b in batch], dim=0)
    tracks = torch.stack([b.tracks for b in batch], dim=0)
    return images, tracks


class SmokeConvVAE(nn.Module):
    """Tiny encoder for CPU smoke tests (not a real VAE)."""

    def __init__(self, latent_channels: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, latent_channels, 4, stride=2, padding=1),
        )
        self.scaling_factor = 0.18215

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.net(images) * self.scaling_factor


class SmokeUNet(nn.Module):
    """Minimal UNet-shaped module with a mid_block attribute."""

    def __init__(self, latent_channels: int = 4, hidden: int = 64) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(latent_channels, hidden, 3, padding=1)
        self.mid_block = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
        )
        self.out = nn.Conv2d(hidden, latent_channels, 3, padding=1)
        self.config = type("Cfg", (), {"in_channels": latent_channels})()

    def forward(self, sample, timestep, encoder_hidden_states=None, **kwargs):
        del timestep, encoder_hidden_states, kwargs
        x = self.conv_in(sample)
        x = self.mid_block(x)
        x = self.out(x)
        return type("Out", (), {"sample": x})()


def build_smoke_stack(cfg, device: torch.device):
    vae = SmokeConvVAE().to(device)
    unet = SmokeUNet().to(device)
    adapter_cfg = AdapterConfig(
        feature_dim=cfg.data.feature_dim,
        track_embed_dim=cfg.model.track_embed_dim,
        latent_dim=64,
        num_heads=cfg.model.num_heads,
        num_encoder_layers=cfg.model.num_encoder_layers,
        dropout=cfg.model.dropout,
        condition_dropout=cfg.model.condition_dropout,
    )
    hook = DiffusersUNetMotionHook(
        unet=unet,
        cfg=adapter_cfg,
        inject_block_ids=cfg.model.inject_block_ids,
    ).to(device)
    for p in vae.parameters():
        p.requires_grad = False
    return vae, hook, None


def build_diffusers_stack(cfg, device: torch.device, dtype: torch.dtype):
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    vae = AutoencoderKL.from_pretrained(cfg.model.model_id, subfolder="vae", torch_dtype=dtype).to(device)
    unet = UNet2DConditionModel.from_pretrained(cfg.model.model_id, subfolder="unet", torch_dtype=dtype).to(device)
    tokenizer = CLIPTokenizer.from_pretrained(cfg.model.model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        cfg.model.model_id, subfolder="text_encoder", torch_dtype=dtype
    ).to(device)
    scheduler = DDPMScheduler.from_pretrained(cfg.model.model_id, subfolder="scheduler")

    adapter_cfg = AdapterConfig(
        feature_dim=cfg.data.feature_dim,
        track_embed_dim=cfg.model.track_embed_dim,
        latent_dim=unet.config.block_out_channels[-1],
        num_heads=cfg.model.num_heads,
        num_encoder_layers=cfg.model.num_encoder_layers,
        dropout=cfg.model.dropout,
        condition_dropout=cfg.model.condition_dropout,
    )
    hook = DiffusersUNetMotionHook(
        unet=unet,
        cfg=adapter_cfg,
        inject_block_ids=cfg.model.inject_block_ids,
    ).to(device)

    for p in list(vae.parameters()) + list(text_encoder.parameters()):
        p.requires_grad = False

    return vae, hook, (tokenizer, text_encoder, scheduler)


@torch.no_grad()
def encode_prompt(tokenizer, text_encoder, device, batch_size: int, dtype: torch.dtype):
    tokens = tokenizer(
        [""] * batch_size,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = tokens.input_ids.to(device)
    return text_encoder(input_ids)[0].to(dtype=dtype)


def train_smoke(cfg, device: torch.device) -> None:
    vae, hook, _ = build_smoke_stack(cfg, device)
    dataset = ImageTrackDataset(
        image_dir=cfg.data.image_dir,
        track_dir=cfg.data.track_dir,
        image_size=cfg.train.image_size,
        max_objects=cfg.data.max_objects,
        feature_dim=cfg.data.feature_dim,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        collate_fn=collate_image_tracks,
    )
    params = list(hook.trainable_parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)

    step = 0
    hook.train()
    while step < cfg.train.max_steps:
        for images, tracks in loader:
            images = images.to(device)
            tracks = tracks.to(device)

            latents = vae.encode(images)
            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                cfg.train.num_train_timesteps,
                (images.shape[0],),
                device=device,
            ).long()
            noisy = add_noise_simple(latents, noise, timesteps, cfg.train.num_train_timesteps)

            pred = hook.forward_unet(
                sample=noisy,
                timestep=timesteps,
                encoder_hidden_states=torch.zeros(images.shape[0], 1, 1, device=device),
                tracks=tracks,
            )
            loss = torch.nn.functional.mse_loss(pred, noise)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            step += 1
            if step % cfg.train.log_every == 0:
                print(f"step={step} loss={loss.item():.6f}")
            if step % cfg.checkpoint.save_every_steps == 0:
                ckpt = Path(cfg.checkpoint.dir) / f"diffusion_step_{step:05d}.pt"
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                save_adapter_checkpoint(ckpt, hook, optimizer, epoch=0, step=step, loss=loss.item())
            if step >= cfg.train.max_steps:
                break

    final = Path(cfg.checkpoint.dir) / "diffusion_latest.pt"
    save_adapter_checkpoint(final, hook, optimizer, epoch=0, step=step, loss=loss.item())
    print(f"Smoke diffusion training done. Checkpoint: {final}")


def train_diffusers(cfg, device: torch.device) -> None:
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    vae, hook, extras = build_diffusers_stack(cfg, device, dtype)
    tokenizer, text_encoder, noise_scheduler = extras

    dataset = ImageTrackDataset(
        image_dir=cfg.data.image_dir,
        track_dir=cfg.data.track_dir,
        image_size=cfg.train.image_size,
        max_objects=cfg.data.max_objects,
        feature_dim=cfg.data.feature_dim,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        collate_fn=collate_image_tracks,
    )
    params = list(hook.trainable_parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)

    step = 0
    hook.train()
    while step < cfg.train.max_steps:
        for images, tracks in loader:
            images = images.to(device, dtype=dtype)
            tracks = tracks.to(device)

            with torch.no_grad():
                latents = vae.encode(images).latent_dist.sample() * vae.config.scaling_factor
                encoder_hidden_states = encode_prompt(
                    tokenizer, text_encoder, device, images.shape[0], dtype
                )

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (images.shape[0],),
                device=device,
            ).long()
            noisy = noise_scheduler.add_noise(latents, noise, timesteps)

            pred = hook.forward_unet(
                sample=noisy,
                timestep=timesteps,
                encoder_hidden_states=encoder_hidden_states,
                tracks=tracks,
            )
            loss = torch.nn.functional.mse_loss(pred.float(), noise.float())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            step += 1
            if step % cfg.train.log_every == 0:
                print(f"step={step} loss={loss.item():.6f}")
            if step % cfg.checkpoint.save_every_steps == 0:
                ckpt = Path(cfg.checkpoint.dir) / f"diffusion_step_{step:05d}.pt"
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                save_adapter_checkpoint(ckpt, hook, optimizer, epoch=0, step=step, loss=loss.item())
            if step >= cfg.train.max_steps:
                break

    final = Path(cfg.checkpoint.dir) / "diffusion_latest.pt"
    save_adapter_checkpoint(final, hook, optimizer, epoch=0, step=step, loss=loss.item())
    print(f"Diffusion adapter training done. Checkpoint: {final}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/diffusion_smoke.yaml")
    args = parser.parse_args()

    cfg = load_diffusion_config(args.config)
    set_seed(cfg.seed)

    if cfg.smoke:
        device = torch.device("cpu")
    else:
        if cfg.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but unavailable. Use configs/diffusion_smoke.yaml on CPU "
                "or run on a GPU machine / Colab (see docs/phase3_colab.md)."
            )
        device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")

    print(f"device={device} smoke={cfg.smoke}")

    if cfg.smoke:
        train_smoke(cfg, device)
    else:
        train_diffusers(cfg, device)


if __name__ == "__main__":
    main()
