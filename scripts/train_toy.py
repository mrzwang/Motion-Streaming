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

from motion_adapter.config import load_config
from motion_adapter.data import SyntheticTrackDataset
from motion_adapter.modules import MotionConditionedToyModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate_fn(batch):
    tracks = torch.stack([x.tracks for x in batch], dim=0)
    targets = torch.stack([x.target for x in batch], dim=0)
    return tracks, targets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/toy.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    device = torch.device(cfg.device if cfg.device == "cpu" or torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = SyntheticTrackDataset(
        num_samples=cfg.data.num_samples,
        num_frames=cfg.data.num_frames,
        max_objects=cfg.data.max_objects,
        feature_dim=cfg.data.feature_dim,
        latent_dim=cfg.model.latent_dim,
        seed=cfg.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )

    model = MotionConditionedToyModel(
        feature_dim=cfg.data.feature_dim,
        track_embed_dim=cfg.model.track_embed_dim,
        latent_dim=cfg.model.latent_dim,
        num_heads=cfg.model.num_heads,
        num_encoder_layers=cfg.model.num_encoder_layers,
        dropout=cfg.model.dropout,
    ).to(device)

    # Train only non-frozen parameters. In a real project this mirrors
    # "freeze backbone, train adapter + small heads" for low compute.
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameter tensors: {len(trainable_params)}")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    criterion = torch.nn.MSELoss()

    for epoch in range(cfg.train.epochs):
        model.train()
        running_loss = 0.0
        for step, (tracks, target) in enumerate(loader, start=1):
            tracks = tracks.to(device)
            target = target.to(device)

            # Pseudo base latent. For real integration this would come from
            # the base model latent pipeline/noisy sample representation.
            base_latent = torch.randn(target.shape[0], cfg.model.latent_dim, device=device)

            pred = model(base_latent=base_latent, tracks=tracks)
            loss = criterion(pred, target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if step % cfg.train.log_every == 0:
                avg = running_loss / cfg.train.log_every
                print(f"epoch={epoch+1} step={step} loss={avg:.6f}")
                running_loss = 0.0

    print("Training complete.")


if __name__ == "__main__":
    main()
