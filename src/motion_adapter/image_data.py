"""Paired image frames + track files for diffusion adapter training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from motion_adapter.tracks import list_track_files, load_tracks_npz, normalize_tracks, pad_tracks


@dataclass
class ImageTrackSample:
    image: torch.Tensor
    tracks: torch.Tensor
    clip_id: str


class ImageTrackDataset(Dataset):
    """
    Loads one frame image and a full-clip track tensor per sample.

    Expects track files `clip_x.npz` and images named `clip_x_000.png` (or .jpg).
    """

    def __init__(
        self,
        image_dir: str | Path,
        track_dir: str | Path,
        image_size: int = 256,
        max_objects: int = 2,
        feature_dim: int = 6,
    ) -> None:
        super().__init__()
        self.image_dir = Path(image_dir)
        self.track_dir = Path(track_dir)
        self.max_objects = max_objects
        self.feature_dim = feature_dim
        self.image_size = image_size
        self.track_paths = list_track_files(self.track_dir)
        if not self.track_paths:
            raise FileNotFoundError(f"No tracks in {self.track_dir}")

        self.samples: list[tuple[Path, Path, str]] = []
        for tp in self.track_paths:
            clip_id = tp.stem
            images = sorted(
                list(self.image_dir.glob(f"{clip_id}_*.png"))
                + list(self.image_dir.glob(f"{clip_id}_*.jpg"))
            )
            if not images:
                continue
            for img in images:
                self.samples.append((img, tp, clip_id))
        if not self.samples:
            raise FileNotFoundError(
                f"No paired images in {self.image_dir} for tracks in {self.track_dir}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> ImageTrackSample:
        img_path, track_path, clip_id = self.samples[idx]
        tracks, _ = load_tracks_npz(track_path)
        tracks = pad_tracks(normalize_tracks(tracks), self.max_objects)
        if tracks.shape[-1] != self.feature_dim:
            raise ValueError(f"Expected feature_dim={self.feature_dim}, got {tracks.shape[-1]}")

        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError("Pillow is required for ImageTrackDataset") from exc

        image = Image.open(img_path).convert("RGB").resize((self.image_size, self.image_size))
        image_tensor = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)

        return ImageTrackSample(
            image=image_tensor,
            tracks=tracks.float(),
            clip_id=clip_id,
        )
