#!/usr/bin/env bash
# Train every run of the controlled experiment, one at a time, in this order:
# input size 640 and 1280 with seed 0, then seed 1, then seed 2. Pairs finish together, so
# stopping early still leaves a balanced comparison. A run whose results/training/<name>/run.json
# already exists is skipped, so the script can be restarted after an interruption.
#
# Usage: bash src/run_experiments.sh [EPOCHS]    (default 50; logs go to logs/<name>.log)
set -euo pipefail
cd "$(dirname "$0")/.."
EPOCHS="${1:-50}"
PY="${PYTHON:-.venv/bin/python}"
mkdir -p logs

for seed in 0 1 2; do
  for imgsz in 640 1280; do
    name="img${imgsz}-s${seed}"
    if [[ -f "results/training/${name}/run.json" ]]; then
      echo "skip ${name} (done)"
      continue
    fi
    if [[ -d "runs/${name}" ]]; then
      echo "runs/${name} exists from an interrupted run; move it aside before restarting" >&2
      exit 1
    fi
    echo "$(date '+%F %T') start ${name}"
    "$PY" src/train.py --name "$name" --imgsz "$imgsz" --epochs "$EPOCHS" --seed "$seed" > "logs/${name}.log" 2>&1
    echo "$(date '+%F %T') done ${name}"
  done
done
