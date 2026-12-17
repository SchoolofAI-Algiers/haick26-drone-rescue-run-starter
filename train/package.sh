#!/bin/bash
# usage: train/package.sh path/to/weights.npz  -> submission.zip (agent.py at zip root)
set -e; cd "$(dirname "$0")/.."
cp "$1" submission/best_weights/policy.npz
rm -f submission.zip; (cd submission && find . -name __pycache__ -prune -o -type f -print | zip -q ../submission.zip -@)
unzip -l submission.zip
