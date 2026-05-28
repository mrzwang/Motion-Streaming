#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-smoke}"

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Missing virtual env python at ${PYTHON_BIN}"
  echo "Create it first, then install requirements."
  exit 1
fi

cd "${ROOT_DIR}"

run_smoke() {
  echo "[1/4] Preparing toy tracks..."
  "${PYTHON_BIN}" scripts/prepare_track_dataset.py --out data/tracks_toy --num-clips 64

  echo "[2/4] Preparing toy frames..."
  "${PYTHON_BIN}" scripts/prepare_smoke_frames.py --track-dir data/tracks_toy --out data/frames_toy

  echo "[3/4] Training diffusion smoke adapter..."
  "${PYTHON_BIN}" scripts/train_diffusion_adapter.py --config configs/diffusion_smoke.yaml

  echo "[4/4] Generating trajectory comparison plot..."
  "${PYTHON_BIN}" scripts/demo_motion_control.py \
    --tracks-a data/tracks_toy/clip_0000.npz \
    --tracks-b data/tracks_toy/clip_0001.npz \
    --out-dir outputs/demo

  echo "Smoke run complete."
}

print_report_targets() {
  echo "Run artifacts checklist:"
  echo "- checkpoints/diffusion_smoke/diffusion_latest.pt (CPU smoke)"
  echo "- outputs/demo/trajectory_comparison.png"
  echo ""
  echo "For real GPU run, add:"
  echo "- checkpoints/diffusion/diffusion_latest.pt"
  echo "- outputs/demo/sample_tracks_a.png"
  echo "- outputs/demo/sample_tracks_b.png"
}

case "${MODE}" in
  smoke)
    run_smoke
    ;;
  report)
    print_report_targets
    ;;
  *)
    echo "Usage: bash scripts/run_minimal_pipeline.sh [smoke|report]"
    exit 1
    ;;
esac
