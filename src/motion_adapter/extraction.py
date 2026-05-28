"""CPU-friendly motion track extraction from video (OpenCV)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from motion_adapter.tracks import DEFAULT_FEATURE_DIM, save_tracks_npz


def _require_cv2():
    try:
        import cv2  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "opencv-python-headless is required for video extraction. "
            "Install with: pip install opencv-python-headless"
        ) from exc


def extract_tracks_opencv(
    video_path: str | Path,
    num_frames: int = 16,
    max_objects: int = 1,
) -> np.ndarray:
    """
    Extract coarse single-object tracks using background subtraction.

    Returns float32 array [T, N, F] with F=DEFAULT_FEATURE_DIM.
    """
    _require_cv2()
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or num_frames
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1

    indices = np.linspace(0, max(total - 1, 0), num_frames, dtype=int)
    subtractor = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=False)

    boxes: list[list[float]] = []
    for target_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(target_idx))
        ok, frame = cap.read()
        if not ok:
            boxes.append([0.5, 0.5, 0.1, 0.1, 0.0, 0.0])
            continue

        fg = subtractor.apply(frame)
        fg = cv2.medianBlur(fg, 5)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            boxes.append([0.5, 0.5, 0.1, 0.1, 0.0, 0.0])
            continue

        contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(contour)
        cx = (x + w / 2) / frame_w
        cy = (y + h / 2) / frame_h
        nw = w / frame_w
        nh = h / frame_h
        conf = min(1.0, (w * h) / (frame_w * frame_h + 1e-6) * 10.0)
        boxes.append([cx, cy, nw, nh, conf, 0.0])

    cap.release()

    arr = np.asarray(boxes, dtype=np.float32)  # [T, F]
    if max_objects > 1:
        # Duplicate single detection slot for additional object slots (padded empty).
        out = np.zeros((num_frames, max_objects, DEFAULT_FEATURE_DIM), dtype=np.float32)
        out[:, 0, :] = arr
        return out
    return arr[:, np.newaxis, :]


def export_video_tracks(
    video_path: str | Path,
    out_npz: str | Path,
    num_frames: int = 16,
    max_objects: int = 1,
    export_frames_dir: str | Path | None = None,
) -> Path:
    """Extract tracks and optionally write sampled RGB frames for diffusion training."""
    _require_cv2()
    import cv2

    video_path = Path(video_path)
    tracks = extract_tracks_opencv(video_path, num_frames=num_frames, max_objects=max_objects)
    clip_id = video_path.stem
    save_tracks_npz(
        out_npz,
        tracks,
        meta={"clip_id": clip_id, "source": str(video_path), "method": "opencv_mog2"},
    )

    if export_frames_dir is not None:
        export_frames_dir = Path(export_frames_dir)
        export_frames_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or num_frames
        indices = np.linspace(0, max(total - 1, 0), num_frames, dtype=int)
        for i, idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            out_path = export_frames_dir / f"{clip_id}_{i:03d}.png"
            try:
                from PIL import Image

                Image.fromarray(rgb).save(out_path)
            except ImportError:
                import cv2 as cv

                cv.imwrite(str(out_path), frame)
        cap.release()

    return Path(out_npz)
