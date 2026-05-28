"""Create tiny RGB frames paired with existing track NPZ files (CPU smoke data)."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from motion_adapter.tracks import list_track_files, load_tracks_npz  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-dir", type=str, default="data/tracks_toy")
    parser.add_argument("--out", type=str, default="data/frames_toy")
    parser.add_argument("--image-size", type=int, default=64)
    args = parser.parse_args()

    try:
        from PIL import Image
    except ImportError as exc:
        raise SystemExit("Install Pillow: pip install pillow") from exc

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = list_track_files(args.track_dir)
    if not paths:
        raise SystemExit(f"No tracks in {args.track_dir}. Run prepare_track_dataset.py first.")

    for tp in paths:
        tracks, _ = load_tracks_npz(tp)
        clip_id = tp.stem
        timesteps = tracks.shape[0]
        for t in range(timesteps):
            cx, cy = float(tracks[t, 0, 0]), float(tracks[t, 0, 1])
            color = np.array(
                [int(255 * cx), int(255 * cy), int(120 + 100 * t / max(timesteps, 1))],
                dtype=np.uint8,
            )
            img = np.zeros((args.image_size, args.image_size, 3), dtype=np.uint8)
            img[:, :] = color
            Image.fromarray(img).save(out_dir / f"{clip_id}_{t:03d}.png")

    print(f"Wrote frames for {len(paths)} clips to {out_dir}")


if __name__ == "__main__":
    main()
