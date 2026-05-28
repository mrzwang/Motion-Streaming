# Motion Prompting Adapter (Starter)

This project provides a lightweight motion/track conditioning adapter that can be attached to a frozen diffusion-style backbone.

## What is included

- Track encoder (`[B, T, N, F] -> [B, T*N, D]` tokens)
- Cross-attention adapter blocks for motion injection
- File-based track pipeline (`.npz` format)
- CPU smoke training/evaluation path
- Optional Diffusers integration path for GPU runs

## Quickstart

1. Create a Python environment (3.10+ recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
pip install -r requirements-diffusers.txt
```

3. Validate core modules:

```bash
python scripts/smoke_adapter_integration.py
python scripts/smoke_diffusers_hook.py
```

4. Run minimal CPU pipeline:

```bash
bash scripts/run_minimal_pipeline.sh smoke
bash scripts/run_minimal_pipeline.sh report
```

## Common commands

### Toy training

```bash
python scripts/train_toy.py --config configs/toy.yaml
```

### File-based adapter training

```bash
python scripts/prepare_track_dataset.py --out data/tracks_toy --num-clips 128
python scripts/train_adapter.py --config configs/adapter.yaml
```

### Video track extraction

```bash
python scripts/extract_tracks_from_video.py \
  --video path/to/clip.mp4 \
  --out-npz data/tracks/clip.npz \
  --frames-dir data/frames \
  --num-frames 16
```

### Diffusion adapter training

CPU smoke:

```bash
python scripts/train_diffusion_adapter.py --config configs/diffusion_smoke.yaml
```

GPU config:

```bash
python scripts/train_diffusion_adapter.py --config configs/diffusion.yaml
```

### Demo output

```bash
python scripts/demo_motion_control.py \
  --tracks-a data/tracks_toy/clip_0000.npz \
  --tracks-b data/tracks_toy/clip_0001.npz \
  --out-dir outputs/demo
```

Optional generation (GPU):

```bash
python scripts/demo_motion_control.py \
  --tracks-a data/tracks/clip_a.npz \
  --tracks-b data/tracks/clip_b.npz \
  --out-dir outputs/demo \
  --generate \
  --checkpoint checkpoints/diffusion/diffusion_latest.pt
```

## Project layout

- `src/motion_adapter/`: model modules, integration helpers, data utilities
- `scripts/`: training, extraction, smoke tests, demo scripts
- `configs/`: ready-to-run config files

## Next steps

1. Replace OpenCV track extraction with a stronger detector+tracker.
2. Inject adapters into additional backbone blocks.
3. Benchmark control quality and runtime latency.
