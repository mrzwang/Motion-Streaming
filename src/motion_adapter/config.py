from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    source: str  # "synthetic" | "files"
    num_samples: int
    num_frames: int
    max_objects: int
    feature_dim: int
    track_dir: str = "data/tracks_toy"


@dataclass
class ModelConfig:
    track_embed_dim: int
    latent_dim: int
    num_heads: int
    num_encoder_layers: int
    dropout: float
    condition_dropout: float = 0.1
    num_blocks: int = 3
    seq_len: int = 8


@dataclass
class TrainConfig:
    batch_size: int
    lr: float
    weight_decay: float
    epochs: int
    log_every: int


@dataclass
class CheckpointConfig:
    dir: str
    save_every_epochs: int


@dataclass
class ExperimentConfig:
    seed: int
    device: str
    data: DataConfig
    model: ModelConfig
    train: TrainConfig
    checkpoint: CheckpointConfig


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    data_raw = dict(raw["data"])
    data_raw.setdefault("source", "synthetic")
    data_raw.setdefault("track_dir", "data/tracks_toy")
    ckpt_raw = dict(raw.get("checkpoint", {}))
    ckpt_raw.setdefault("dir", "checkpoints")
    ckpt_raw.setdefault("save_every_epochs", 1)

    return ExperimentConfig(
        seed=raw["seed"],
        device=raw["device"],
        data=DataConfig(**data_raw),
        model=ModelConfig(**raw["model"]),
        train=TrainConfig(**raw["train"]),
        checkpoint=CheckpointConfig(**ckpt_raw),
    )
