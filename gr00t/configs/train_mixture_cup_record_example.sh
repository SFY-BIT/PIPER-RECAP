#!/usr/bin/env bash
set -euo pipefail

# Example: local V3 mixture training using cup_hil + record
# Fill POLICY_PATH with your actual pretrained policy directory (e.g. pi0.5 base)

POLICY_PATH="/path/to/your/policy"

HF_DATASETS_CACHE=/tmp/hf_datasets_cache \
python -m lerobot.scripts.lerobot_train \
  --policy.path="$POLICY_PATH" \
  --dataset.repo_id="unused" \
  --dataset.use_imagenet_stats=false \
  --dataset.mixture_datasets='[{"path":"/mnt/hdd/sfy/piper_pi0.5_pick_cup_valuetest_hil","weight":1.0},{"path":"/mnt/hdd/sfy/record","weight":1.0}]' \
  --batch_size=8 \
  --steps=20000 \
  --num_workers=4 \
  --save_freq=5000 \
  --eval_freq=0 \
  --job_name="pi05_mixture_cup_record"
