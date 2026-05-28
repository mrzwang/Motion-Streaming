from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class DiffusionDataConfig:
    track_dir: str
    image_dir: str
    num_frames: int
    max_objects: int
    feature_dim: int


@dataclass
class DiffusionModelConfig:
    model_id: str
    track_embed_dim: int
    num_heads: int
    num_encoder_layers: int
    dropout: float
    condition_dropout: float
    inject_block_ids: tuple[str, ...]


@dataclass
class DiffusionTrainConfig:
    batch_size: int
    lr: float
    weight_decay: float
    max_steps: int
    log_every: int
    image_size: int
    num_train_timesteps: int


@dataclass
class DiffusionCheckpointConfig:
    dir: str
    save_every_steps: int


@dataclass
class DiffusionExperimentConfig:
    seed: int
    device: str
    smoke: bool
    data: DiffusionDataConfig
    model: DiffusionModelConfig
    train: DiffusionTrainConfig
    checkpoint: DiffusionCheckpointConfig


def load_diffusion_config(path: str | Path) -> DiffusionExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    model_raw = dict(raw["model"])
    inject = model_raw.pop("inject_block_ids", ["mid_block"])
    if isinstance(inject, list):
        inject = tuple(inject)

    ckpt = dict(raw.get("checkpoint", {}))
    ckpt.setdefault("dir", "checkpoints/diffusion")
    ckpt.setdefault("save_every_steps", 100)

    return DiffusionExperimentConfig(
        seed=raw.get("seed", 42),
        device=raw.get("device", "cpu"),
        smoke=raw.get("smoke", False),
        data=DiffusionDataConfig(**raw["data"]),
        model=DiffusionModelConfig(**model_raw, inject_block_ids=inject),
        train=DiffusionTrainConfig(**raw["train"]),
        checkpoint=DiffusionCheckpointConfig(**ckpt),
    )
