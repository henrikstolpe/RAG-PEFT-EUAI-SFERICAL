#!/usr/bin/env bash
# Set up the project on a Linux machine with an NVIDIA GPU (tested target: GB300, aarch64, driver >= 580).
#
#   bash setup.sh            create .venv, install the pinned packages, check the machine
#   bash setup.sh --online   also check the Hugging Face token and the access to the Gemma models
#
# Needs: Linux, Python 3.11 or 3.12 with the venv module, the NVIDIA driver (the CUDA toolkit is NOT needed:
# the CUDA libraries come with the pip packages), git, and internet access to PyPI.
# Set PYTHON=/path/to/python3.12 to choose the interpreter.
set -euo pipefail
cd "$(dirname "$0")"

say()  { printf '\n==> %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = "Linux" ] || fail "Linux is required (this is $(uname -s))."
ARCH="$(uname -m)"

say "Python"
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      version="$("$candidate" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
      case "$version" in 3.11|3.12) PY="$candidate"; break ;; esac
    fi
  done
fi
[ -n "$PY" ] || fail "Python 3.11 or 3.12 not found. Install it (for example: sudo apt install python3.12 python3.12-venv) or set PYTHON=/path/to/python."
echo "using $PY ($("$PY" --version))"

say "NVIDIA driver"
command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi not found: install the NVIDIA driver (>= 580), or start the container with GPU access."
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "$GPU, driver $DRIVER"
[ "${DRIVER%%.*}" -ge 580 ] || fail "driver $DRIVER is too old: CUDA 13 (needed for GB300) requires driver >= 580."

say "Virtual environment (.venv)"
if [ ! -d .venv ]; then
  "$PY" -m venv .venv || fail "could not create the virtual environment (Ubuntu: sudo apt install python3-venv, or python3.12-venv)."
fi
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install --upgrade pip -q

say "Python packages (several GB, a few minutes)"
PYTAG="py$(python -c 'import sys; print("%d%d" % sys.version_info[:2])')"
CONSTRAINTS="constraints/linux-${ARCH}-${PYTAG}.txt"
if [ -f "$CONSTRAINTS" ]; then
  echo "installing requirements.txt with the pinned versions in $CONSTRAINTS"
  pip install -r requirements.txt -c "$CONSTRAINTS"
else
  warn "no pinned constraints for ${ARCH} / ${PYTAG}; installing requirements.txt only (transitive versions may differ from the tested set)"
  pip install -r requirements.txt
fi

say "Checking the machine"
python check_env.py "$@" || {
  warn "check_env.py found problems (see above)."
  exit 1
}

cat <<'EOF'

Setup finished. Next steps:
  source .venv/bin/activate
  export HF_TOKEN="hf_..."                   # a read token; accept the Gemma licences first (see README)
  python run_gate_pipeline.py                # data, index, gate training
  python run_gate_eval.py                    # evaluation with the trained gate
  python rag.py chat --gate gemma --gate_adapter outputs/gate-lora   # chat in the terminal
EOF
