#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.python"
if [ ! -x .venv/bin/python ]; then uv venv --python 3.11.18 .venv; fi
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e .
printf 'Ready. Run: source .venv/bin/activate\n'
