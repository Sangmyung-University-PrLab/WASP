#!/usr/bin/env bash
set -euo pipefail

EXP_ID="${1:-1}"
ROOT="${2:-./results}"
OUT_DIR="${3:-./results/task_probing}"

python task_probing.py \
  --exp_id "${EXP_ID}" \
  --root "${ROOT}" \
  --out_dir "${OUT_DIR}" \
  "${@:4}"
