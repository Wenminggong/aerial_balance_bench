#!/usr/bin/env bash
set -euo pipefail
HPI_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
HPI_INTERPRETER="${HPI_PYTHON:-/home/wenminggong/anaconda3/envs/isaac-sim/bin/python}"
cd "$HPI_ROOT"
exec "$HPI_INTERPRETER" "$HPI_ROOT/human_prediction_impact/scripts/run_study.py" "$@"
