#!/usr/bin/env bash
set -euo pipefail

EXP_ID="${1:-1}"
ROOT="${2:-./results}"

python metric_eval.py \
  --exp_id "${EXP_ID}" \
  --root "${ROOT}" \
  "${@:3}"
