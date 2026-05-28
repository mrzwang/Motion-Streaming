"""Track tensor I/O and normalization utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Per-object features: x, y, w, h, confidence, class_id (normalized where noted).
TRACK_FEATURE_NAMES = ("x", "y", "w", "h", "confidence", "class_id")
DEFAULT_FEATURE_DIM = len(TRACK_FEATURE_NAMES)


def normalize_tracks(tracks: torch.Tensor) -> torch.Tensor:
    """
  Normalize box coordinates to roughly [0, 1].

  Expects tracks[..., 0:4] as x, y, w, h in pixel or [0,1] space.
  Confidence and class_id are passed through unchanged.
  """
    out = tracks.clone()
    spatial = out[..., 0:4]
    if spatial.numel() > 0 and spatial.max() > 1.5:
        # Heuristic: values look like pixel coords; caller should pass image size later.
        pass
    out[..., 0:4] = spatial.clamp(0.0, 1.0)
    out[..., 4:5] = out[..., 4:5].clamp(0.0, 1.0)
    return out


def pad_tracks(
    tracks: torch.Tensor,
    max_objects: int,
) -> torch.Tensor:
    """Pad or truncate object dimension to max_objects. Shape: [T, N, F]."""
    timesteps, num_objects, feat = tracks.shape
    if num_objects == max_objects:
        return tracks
    if num_objects > max_objects:
        return tracks[:, :max_objects, :]
    pad = torch.zeros(timesteps, max_objects - num_objects, feat, dtype=tracks.dtype)
    return torch.cat([tracks, pad], dim=1)


def save_tracks_npz(path: str | Path, tracks: np.ndarray | torch.Tensor, meta: dict[str, Any] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = tracks.detach().cpu().numpy() if isinstance(tracks, torch.Tensor) else np.asarray(tracks, dtype=np.float32)
    payload: dict[str, Any] = {"tracks": arr.astype(np.float32)}
    if meta:
        payload["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **payload)


def load_tracks_npz(path: str | Path) -> tuple[torch.Tensor, dict[str, Any]]:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        tracks = torch.from_numpy(data["tracks"].astype(np.float32))
        meta: dict[str, Any] = {}
        if "meta_json" in data:
            meta = json.loads(str(data["meta_json"]))
    return tracks, meta


def list_track_files(track_dir: str | Path, suffix: str = ".npz") -> list[Path]:
    root = Path(track_dir)
    if not root.exists():
        return []
    return sorted(p for p in root.rglob(f"*{suffix}") if p.is_file())
