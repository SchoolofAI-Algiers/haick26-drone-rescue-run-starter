#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"

"$PYTHON" train/ppo.py --minutes 30 --workers 8 --batch 16384 --out runs/a --eval-every 2
test -s runs/a/best.npz
bash train/package.sh runs/a/best.npz
