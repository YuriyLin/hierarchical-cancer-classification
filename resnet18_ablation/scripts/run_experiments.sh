#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export TORCH_HOME="$PWD/.cache/torch"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
if [ -z "${SSL_CERT_FILE:-}" ] && [ -f /etc/ssl/cert.pem ]; then export SSL_CERT_FILE=/etc/ssl/cert.pem; fi
root="${1:?Usage: bash scripts/run_experiments.sh DATA_ROOT MANIFEST [EPOCHS] [OUTPUT_PREFIX]}"
manifest="${2:?Manifest is required}"
epochs="${3:-5}"
prefix="${4:-runs/formal}"
for experiment in A B C; do
  .venv/bin/python -m multicancer.train train --root "$root" --manifest "$manifest" \
    --experiment "$experiment" --epochs "$epochs" --out "${prefix}_$experiment"
done
