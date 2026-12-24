#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export TORCH_HOME="$PWD/.cache/torch"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
if [ -z "${SSL_CERT_FILE:-}" ] && [ -f /etc/ssl/cert.pem ]; then export SSL_CERT_FILE=/etc/ssl/cert.pem; fi
for experiment in A B C; do
  .venv/bin/python -m multicancer.train train --root data/sample --manifest data/sample_manifest.json \
    --experiment "$experiment" --epochs 1 --max-batches 2 --out "runs/smoke_$experiment"
done
.venv/bin/python -m multicancer.train evaluate --root data/sample --manifest data/sample_manifest.json \
  --checkpoint runs/smoke_C/best.pt --out runs/smoke_test
