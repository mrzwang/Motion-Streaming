from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from motion_adapter.tracks import list_track_files, load_tracks_npz, normalize_tracks, pad_tracks


@dataclass
class Sample:
    tracks: torch.Tensor
    target: torch.Tensor
    clip_id: str = ""


class SyntheticTrackDataset(Dataset):
    """
    Generates toy motion tracks and a target latent to regress.

    Track format per timestep/object: [x, y, w, h, confidence, class_id].
    """

    def __init__(
        self,
        num_samples: int,
        num_frames: int,
        max_objects: int,
        feature_dim: int,
        latent_dim: int,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.num_frames = num_frames
        self.max_objects = max_objects
        self.feature_dim = feature_dim
        self.latent_dim = latent_dim
        self.gen = torch.Generator().manual_seed(seed)

        self._projection = torch.randn(
            num_frames * max_objects * feature_dim, latent_dim, generator=self.gen
        ) / (num_frames * max_objects * feature_dim) ** 0.5

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Sample:
        del idx
        tracks = torch.rand(
            self.num_frames, self.max_objects, self.feature_dim, generator=self.gen
        )
        flattened = tracks.reshape(-1)
        target = torch.tanh(flattened @ self._projection)
        return Sample(tracks=tracks.float(), target=target.float(), clip_id="")


class TrackFileDataset(Dataset):
    """
    Loads precomputed track files (.npz) from disk.

    Each file must contain array `tracks` with shape [T, N, F].
    Target is computed the same way as synthetic data so toy training still works.
    """

    def __init__(
        self,
        track_dir: str | Path,
        max_objects: int,
        feature_dim: int,
        latent_dim: int,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.track_dir = Path(track_dir)
        self.max_objects = max_objects
        self.feature_dim = feature_dim
        self.latent_dim = latent_dim
        self.paths = list_track_files(self.track_dir)
        if not self.paths:
            raise FileNotFoundError(f"No .npz track files found under {self.track_dir}")

        gen = torch.Generator().manual_seed(seed)
        # Fixed projection per dataset (not per file) for stable regression target.
        flat_dim = 512  # upper bound; recomputed per sample below
        self._projection_cache: dict[int, torch.Tensor] = {}
        self._gen = gen

    def _projection(self, flat_dim: int) -> torch.Tensor:
        if flat_dim not in self._projection_cache:
            self._projection_cache[flat_dim] = (
                torch.randn(flat_dim, self.latent_dim, generator=self._gen)
                / flat_dim**0.5
            )
        return self._projection_cache[flat_dim]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Sample:
        path = self.paths[idx]
        tracks, meta = load_tracks_npz(path)
        tracks = normalize_tracks(tracks)
        tracks = pad_tracks(tracks, self.max_objects)
        if tracks.shape[-1] != self.feature_dim:
            raise ValueError(
                f"{path}: expected feature_dim={self.feature_dim}, got {tracks.shape[-1]}"
            )
        flattened = tracks.reshape(-1)
        target = torch.tanh(flattened @ self._projection(flattened.numel()))
        clip_id = meta.get("clip_id", path.stem)
        return Sample(tracks=tracks.float(), target=target.float(), clip_id=str(clip_id))
