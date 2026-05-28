"""Train motion adapter stack (conditioner + injected blocks) with checkpoints."""

import argparse
import random
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from motion_adapter.backbone import StackedToyBackboneAdapter  # noqa: E402
from motion_adapter.checkpointing import save_adapter_checkpoint  # noqa: E402
from motion_adapter.config import load_config  # noqa: E402
from motion_adapter.data import SyntheticTrackDataset, TrackFileDataset  # noqa: E402
from motion_adapter.integration import AdapterConfig  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate_fn(batch):
    tracks = torch.stack([x.tracks for x in batch], dim=0)
    targets = torch.stack([x.target for x in batch], dim=0)
    return tracks, targets


def build_dataset(cfg):
    if cfg.data.source == "synthetic":
        return SyntheticTrackDataset(
            num_samples=cfg.data.num_samples,
            num_frames=cfg.data.num_frames,
            max_objects=cfg.data.max_objects,
            feature_dim=cfg.data.feature_dim,
            latent_dim=cfg.model.latent_dim,
            seed=cfg.seed,
        )
    if cfg.data.source == "files":
        return TrackFileDataset(
            track_dir=cfg.data.track_dir,
            max_objects=cfg.data.max_objects,
            feature_dim=cfg.data.feature_dim,
            latent_dim=cfg.model.latent_dim,
            seed=cfg.seed,
        )
    raise ValueError(f"Unknown data.source: {cfg.data.source}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/adapter.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    device = torch.device(cfg.device if cfg.device == "cpu" or torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Data source: {cfg.data.source}")

    dataset = build_dataset(cfg)
    loader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )

    adapter_cfg = AdapterConfig(
        feature_dim=cfg.data.feature_dim,
        track_embed_dim=cfg.model.track_embed_dim,
        latent_dim=cfg.model.latent_dim,
        num_heads=cfg.model.num_heads,
        num_encoder_layers=cfg.model.num_encoder_layers,
        dropout=cfg.model.dropout,
        condition_dropout=cfg.model.condition_dropout,
    )
    num_blocks = cfg.model.num_blocks
    seq_len = cfg.model.seq_len

    model = StackedToyBackboneAdapter(
        cfg=adapter_cfg,
        num_blocks=num_blocks,
        seq_len=seq_len,
    ).to(device)

    trainable = list(model.trainable_parameters())
    print(f"Trainable parameter tensors: {len(trainable)}")

    optimizer = torch.optim.AdamW(
        trainable,
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    criterion = torch.nn.MSELoss()

    ckpt_dir = Path(cfg.checkpoint.dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    global_step = 0

    for epoch in range(cfg.train.epochs):
        model.train()
        running_loss = 0.0
        epoch_loss = 0.0
        num_batches = 0

        for step, (tracks, target) in enumerate(loader, start=1):
            tracks = tracks.to(device)
            target = target.to(device)

            hidden = torch.randn(tracks.shape[0], seq_len, cfg.model.latent_dim, device=device)
            out = model.forward_with_condition(hidden, tracks)
            pred = out.mean(dim=1)
            loss = criterion(pred, target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            global_step += 1
            running_loss += loss.item()
            epoch_loss += loss.item()
            num_batches += 1

            if step % cfg.train.log_every == 0:
                avg = running_loss / cfg.train.log_every
                print(f"epoch={epoch+1} step={step} loss={avg:.6f}")
                running_loss = 0.0

        mean_epoch_loss = epoch_loss / max(num_batches, 1)
        if (epoch + 1) % cfg.checkpoint.save_every_epochs == 0:
            ckpt_path = ckpt_dir / f"adapter_epoch_{epoch+1:03d}.pt"
            save_adapter_checkpoint(
                ckpt_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                step=global_step,
                loss=mean_epoch_loss,
                extra={"config": args.config},
            )
            print(f"Saved checkpoint: {ckpt_path}")

    final_path = ckpt_dir / "adapter_latest.pt"
    save_adapter_checkpoint(
        final_path,
        model=model,
        optimizer=optimizer,
        epoch=cfg.train.epochs,
        step=global_step,
        loss=mean_epoch_loss,
        extra={"config": args.config},
    )
    print(f"Training complete. Latest checkpoint: {final_path}")


if __name__ == "__main__":
    main()
