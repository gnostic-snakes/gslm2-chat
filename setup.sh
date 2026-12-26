#!/usr/bin/env bash
# One-command portable setup for GSLM2-Chat (Linux, Windows+WSL2, RunPod).
# Creates two lightweight isolated virtual environments:
#   .venv_native -> CPU SpidR 2.0 + Duration Predictor + HiFi-GAN Vocoder + Nearfield Web UI
#   .venv_lm     -> GPU fairseq2 + GSLM2-6.5B Multi-Stream OPT + Chat-SFT LoRA
# And downloads the required Hugging Face checkpoints into ./checkpoints/

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CKPT_DIR="${GSLM2_CHECKPOINTS_DIR:-$REPO_DIR/checkpoints}"
SKIP_DOWNLOADS=0
MODEL_SIZE="6.5b"

for arg in "$@"; do
  case "$arg" in
    --skip-downloads) SKIP_DOWNLOADS=1 ;;
    --model=*) MODEL_SIZE="${arg#*=}" ;;
    --help|-h)
      echo "Usage: ./setup.sh [--skip-downloads] [--model=6.5b|300m|90m]"
      exit 0
      ;;
  esac
done

echo "=== GSLM2-Chat Portable Setup ==="
echo "Repo:        $REPO_DIR"
echo "Checkpoints: $CKPT_DIR"
echo "Base model:  facebook/gslm2-${MODEL_SIZE}"

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[Warn] ffmpeg not found on PATH. Install it (e.g. 'sudo apt install -y ffmpeg' or 'brew install ffmpeg') so Web UI audio decoding works."
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "[1/5] Installing uv package manager..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

mkdir -p "$REPO_DIR/.third_party" "$CKPT_DIR"
GSLM2_SRC="$REPO_DIR/.third_party/gslm2"
if [ ! -d "$GSLM2_SRC" ]; then
  echo "[2/5] Cloning Meta FAIR facebookresearch/gslm2..."
  git clone --depth 1 https://github.com/facebookresearch/gslm2.git "$GSLM2_SRC"
else
  echo "[2/5] facebookresearch/gslm2 already cloned."
fi

# 1. Native env (CPU encoder + duration + vocoder + FastAPI Web UI)
echo "[3/5] Setting up .venv_native (CPU SpidR 2.0 + Vocoder + Web UI)..."
if [ ! -x "$REPO_DIR/.venv_native/bin/python" ]; then
  uv venv "$REPO_DIR/.venv_native" --python 3.12
fi
uv pip install --python "$REPO_DIR/.venv_native/bin/python" \
  torch torchaudio numpy soundfile scipy pyyaml huggingface_hub \
  fastapi uvicorn python-multipart sounddevice
uv pip install --python "$REPO_DIR/.venv_native/bin/python" --no-deps -e "$GSLM2_SRC"

# 2. LM env (fairseq2 + GSLM2-6.5B GPU worker)
echo "[4/5] Setting up .venv_lm (fairseq2 + GSLM2 LM GPU worker)..."
if [ ! -x "$REPO_DIR/.venv_lm/bin/python" ]; then
  uv venv "$REPO_DIR/.venv_lm" --python 3.12
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "  NVIDIA GPU detected -> installing CUDA PyTorch + fairseq2..."
  uv pip install --python "$REPO_DIR/.venv_lm/bin/python" \
    --index-url https://download.pytorch.org/whl/cu128 torch
  uv pip install --python "$REPO_DIR/.venv_lm/bin/python" \
    fairseq2 pyyaml huggingface_hub
else
  echo "  No NVIDIA GPU detected -> installing default PyTorch (MPS/CPU experimental) + fairseq2..."
  uv pip install --python "$REPO_DIR/.venv_lm/bin/python" \
    torch fairseq2 pyyaml huggingface_hub
fi
uv pip install --python "$REPO_DIR/.venv_lm/bin/python" --no-deps -e "$GSLM2_SRC"

if [ "$SKIP_DOWNLOADS" -eq 1 ]; then
  echo "[5/5] Skipping checkpoint downloads (--skip-downloads)."
else
  echo "[5/5] Downloading Hugging Face checkpoints into $CKPT_DIR..."
  "$REPO_DIR/.venv_native/bin/python" - <<PY
from pathlib import Path
from huggingface_hub import snapshot_download

ckpt_dir = Path(r"$CKPT_DIR")
model_size = "$MODEL_SIZE"

repos = [
    ("facebook/spidr-2.0", ckpt_dir / "spidr-2.0"),
    ("facebook/gslm2-duration-predictor", ckpt_dir / "gslm2-duration-predictor"),
    ("facebook/gslm2-vocoder", ckpt_dir / "gslm2-vocoder"),
    (f"facebook/gslm2-{model_size}", ckpt_dir / f"gslm2-{model_size}"),
]
if model_size == "6.5b":
    repos.append(("Midwife/gslm2-chat", ckpt_dir / "gslm2-chat"))

for repo_id, dst in repos:
    print(f"  -> {repo_id} => {dst}", flush=True)
    snapshot_download(repo_id=repo_id, local_dir=str(dst))
print("All checkpoints downloaded!", flush=True)
PY
fi

echo ""
echo "Setup complete! Launch the Nearfield Signal Web UI with:"
echo "  ./launch_ui.sh"
echo "Then open http://127.0.0.1:7860 in your browser."
