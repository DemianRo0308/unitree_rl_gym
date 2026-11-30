#!/bin/bash
# Full experiment: walking policy -> domain-randomized fine-tune -> minimal-reward baseline.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
$PY mujoco_train/train.py --run_name full --max_iterations 2000
FULL=$(ls -td logs/g1_mujoco/*_full | head -1)
$PY mujoco_train/train.py --run_name full_dr --domain_rand --max_iterations 500 --resume "$FULL/model_2000.pt"
$PY mujoco_train/train.py --run_name minimal --reward_set minimal --max_iterations 500
