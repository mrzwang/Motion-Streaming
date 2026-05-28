"""Export synthetic track .npz files for file-based training."""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from motion_adapter.tracks import save_tracks_npz  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Write synthetic track NPZ files.")
    parser.add_argument("--out", type=str, default="data/tracks_toy")
    parser.add_argument("--num-clips", type=int, default=128)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--max-objects", type=int, default=2)
    parser.add_argument("--feature-dim", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(args.seed)

    for i in range(args.num_clips):
        tracks = torch.rand(
            args.num_frames,
            args.max_objects,
            args.feature_dim,
            generator=gen,
        )
        clip_id = f"clip_{i:04d}"
        save_tracks_npz(
            out_dir / f"{clip_id}.npz",
            tracks,
            meta={"clip_id": clip_id, "source": "synthetic"},
        )

    print(f"Wrote {args.num_clips} track files to {out_dir}")


if __name__ == "__main__":
    main()
