"""Extract motion tracks (and optional frames) from a video file."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from motion_adapter.extraction import export_video_tracks  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract tracks from video using OpenCV MOG2.")
    parser.add_argument("--video", type=str, required=True, help="Path to input .mp4/.avi")
    parser.add_argument("--out-npz", type=str, default=None, help="Output .npz path")
    parser.add_argument("--frames-dir", type=str, default=None, help="Optional directory for PNG frames")
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--max-objects", type=int, default=1)
    args = parser.parse_args()

    video = Path(args.video)
    out_npz = Path(args.out_npz or f"data/tracks/{video.stem}.npz")
    frames_dir = Path(args.frames_dir) if args.frames_dir else None

    path = export_video_tracks(
        video_path=video,
        out_npz=out_npz,
        num_frames=args.num_frames,
        max_objects=args.max_objects,
        export_frames_dir=frames_dir,
    )
    print(f"Saved tracks: {path}")
    if frames_dir:
        print(f"Frames directory: {frames_dir}")


if __name__ == "__main__":
    main()
