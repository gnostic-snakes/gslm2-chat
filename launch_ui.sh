#!/usr/bin/env bash
# Launch the GSLM2-Chat Nearfield Signal Web UI on Linux, WSL2, or RunPod.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

find_native_python() {
  if [ -n "${GSLM2_NATIVE_PYTHON:-}" ] && [ -x "$GSLM2_NATIVE_PYTHON" ]; then
    echo "$GSLM2_NATIVE_PYTHON"
    return
  fi
  for cand in \
    "$REPO_DIR/.venv_native/bin/python" \
    "$HOME/micromamba/envs/gslm2/bin/python" \
    "$HOME/conda/envs/gslm2/bin/python" \
    "$HOME/miniconda3/envs/gslm2/bin/python"
  do
    if [ -x "$cand" ]; then
      echo "$cand"
      return
    fi
  done
  command -v python3
}

PY="$(find_native_python)"
PY_BIN="$(dirname "$PY")"
export PATH="$PY_BIN:$PATH"

exec "$PY" -u "$REPO_DIR/gslm2_chat/web_ui.py" "$@"
