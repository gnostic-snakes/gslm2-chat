#!/usr/bin/env bash
# Launch the terminal push-to-talk GSLM2-Chat CLI on Linux / macOS.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=""
for cand in \
  "${GSLM2_NATIVE_PYTHON:-}" \
  "$REPO_DIR/.venv_native/bin/python" \
  "$HOME/micromamba/envs/gslm2/bin/python" \
  "$HOME/conda/envs/gslm2/bin/python"
do
  if [ -n "$cand" ] && [ -x "$cand" ]; then
    PY="$cand"
    break
  fi
done
PY="${PY:-python3}"

exec "$PY" -u "$REPO_DIR/gslm2_chat/cli.py" "$@"
