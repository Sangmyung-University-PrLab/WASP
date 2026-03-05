# WASP

This is a clean experiment folder organized for reproducibility checks of the PADS paper.

## Scope
- Keeps only the code required for training, evaluation, stacking, and task probing
- Excludes legacy experiment artifacts (`ckpt`, `tensorboard`, `confusion_matrix`, etc.)
- Removes hardcoded paths and standardizes CLI-based execution

## Folder Structure
```
WASP/
  dataset/
  models/
  utils/
  ml/
  train.py
  trainer.py
  task_probing.py
  run_stacking.py
  metric_eval.py
  experiments.csv
  requirements.txt
  scripts/
```

## Environment Setup
```bash
cd WASP
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Path
- The project uses the `WASP_DATA_ROOT` environment variable first.
- If it is not set, it automatically searches parent paths based on `file_list.csv`.

Example:
```bash
export WASP_DATA_ROOT=/path/to/pads-project-main/data
```

## Run Examples
1. Train (full 5-fold CV)
```bash
python train.py \
  --exp_csv experiments.csv \
  --exp_id 1 \
  --root ./results \
  --data_root ../../data \
  --num_epochs 500 \
  --batch_size 12 \
  --lr 5e-6
```

2. Aggregate training metrics
```bash
python metric_eval.py --exp_id 1 --root ./results
```

## Helper Scripts
You can run the same workflows with simpler wrapper scripts under `scripts/`.
