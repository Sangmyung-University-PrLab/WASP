#!/usr/bin/env bash
set -euo pipefail

MOV_EXP_ID="${1:-1}"
QUEST_EXP_ID="${2:-4}"
ROOT="${3:-./results}"
OUT_DIR="${4:-./results/stacking_pd_vs_hc}"

python run_stacking.py \
  --mov_exp_id "${MOV_EXP_ID}" \
  --quest_exp_id "${QUEST_EXP_ID}" \
  --root "${ROOT}" \
  --out_dir "${OUT_DIR}" \
  "${@:5}"
