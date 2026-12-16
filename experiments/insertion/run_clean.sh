#!/bin/sh
# Isolate both the Python environment and the working directory.
set -eu
src=$(CDPATH= cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=disable
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
cd "$tmp"
uv --no-config venv --python 3.12 "$tmp/venv"
py="$tmp/venv/bin/python"
uv --no-config pip install --default-index https://pypi.org/simple --python "$py" -r "$src/requirements.txt"
uv --no-config pip check --python "$py"
"$py" "$src/test_replay.py"
