"""
Visualize and optionally sample with motion tracks.

CPU (trajectory plots only):
  python scripts/demo_motion_control.py \\
    --tracks-a data/tracks_toy/clip_0000.npz \\
    --tracks-b data/tracks_toy/clip_0001.npz \\
    --out-dir outputs/demo

GPU generation (optional):
  python scripts/demo_motion_control.py ... --generate --checkpoint checkpoints/diffusion_latest.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from motion_adapter.checkpointing import load_adapter_checkpoint  # noqa: E402
from motion_adapter.diffusers_hooks import load_hook_from_pretrained_unet  # noqa: E402
from motion_adapter.integration import AdapterConfig  # noqa: E402
from motion_adapter.tracks import load_tracks_npz  # noqa: E402


def plot_tracks(paths: list[Path], labels: list[str], out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Install matplotlib: pip install matplotlib") from exc

    fig, ax = plt.subplots(figsize=(6, 6))
    for path, label in zip(paths, labels):
        tracks, _ = load_tracks_npz(path)
        xs = tracks[:, 0, 0].numpy()
        ys = tracks[:, 0, 1].numpy()
        ax.plot(xs, ys, marker="o", linewidth=2, label=label)
        ax.scatter([xs[0]], [ys[0]], s=40)
        ax.scatter([xs[-1]], [ys[-1]], s=60, marker="*")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("x (normalized)")
    ax.set_ylabel("y (normalized)")
    ax.set_title("Motion track comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {out_path}")


@torch.no_grad()
def generate_optional(
    checkpoint: Path,
    tracks_path: Path,
    out_image: Path,
    model_id: str,
    prompt: str,
    steps: int,
) -> None:
    if not torch.cuda.is_available():
        print("Skipping generation: CUDA not available.")
        return

    from diffusers import DDIMScheduler, StableDiffusionPipeline

    device = torch.device("cuda")
    dtype = torch.float16

    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    hook = load_hook_from_pretrained_unet(
        model_id,
        AdapterConfig(
            feature_dim=6,
            track_embed_dim=128,
            latent_dim=pipe.unet.config.block_out_channels[-1],
            num_heads=4,
            num_encoder_layers=2,
            dropout=0.1,
            condition_dropout=0.0,
        ),
        inject_block_ids=("mid_block",),
    )
    load_adapter_checkpoint(checkpoint, hook)
    pipe.unet = hook.unet
    pipe = pipe.to(device)

    tracks, _ = load_tracks_npz(tracks_path)
    tracks = tracks.unsqueeze(0).to(device)

    scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")
    pipe.scheduler = scheduler

    latents = torch.randn(
        1,
        pipe.unet.config.in_channels,
        pipe.unet.config.sample_size,
        pipe.unet.config.sample_size,
        device=device,
        dtype=dtype,
    )
    pipe.scheduler.set_timesteps(steps, device=device)
    encoder_hidden_states = pipe._encode_prompt(
        prompt,
        device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=False,
    )

    for t in pipe.scheduler.timesteps:
        noise_pred = hook.forward_unet(
            latents,
            t.unsqueeze(0),
            encoder_hidden_states,
            tracks=tracks,
        )
        latents = pipe.scheduler.step(noise_pred, t, latents).prev_sample

    latents = latents / pipe.vae.config.scaling_factor
    image = pipe.vae.decode(latents).sample
    image = (image / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()[0]

    from PIL import Image

    out_image.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((image * 255).astype("uint8")).save(out_image)
    print(f"Saved generated image: {out_image}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks-a", type=str, required=True)
    parser.add_argument("--tracks-b", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="outputs/demo")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/diffusion/diffusion_latest.pt")
    parser.add_argument("--model-id", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--prompt", type=str, default="a single object on a plain background")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    plot_tracks(
        [Path(args.tracks_a), Path(args.tracks_b)],
        ["tracks_a", "tracks_b"],
        out_dir / "trajectory_comparison.png",
    )

    if args.generate:
        ckpt = Path(args.checkpoint)
        if not ckpt.exists():
            print(f"Checkpoint not found: {ckpt}. Train with train_diffusion_adapter.py first.")
            return
        generate_optional(
            ckpt,
            Path(args.tracks_a),
            out_dir / "sample_tracks_a.png",
            args.model_id,
            args.prompt,
            args.steps,
        )
        generate_optional(
            ckpt,
            Path(args.tracks_b),
            out_dir / "sample_tracks_b.png",
            args.model_id,
            args.prompt,
            args.steps,
        )


if __name__ == "__main__":
    main()
