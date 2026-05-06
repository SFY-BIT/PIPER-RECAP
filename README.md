# GR00T-style Mixture Dataset Scaffold (Evo-RL V3)

This staging area now contains a runnable local V3 mixture loader prototype.

## What works now
- Load multiple local V3 datasets.
- Build weighted mixture groups (`mix_ratio`).
- Expand group paths into concrete datasets.
- Merge `meta/stats.json` across datasets (weighted mean/std + global min/max/q01/q99).
- Read episode-level label distribution from `meta/episodes/*.parquet` (`episode_success`).
- Sample training rows from mixed datasets.

## Key package path
- `gr00t/src/lerobot/datasets/mixture`

## Demo script
```bash
PYTHONPATH=/mnt/hdd/sfy/Evo-RL/gr00t/src \
/mnt/hdd/sfy/Evo-RL/.venv/bin/python \
/mnt/hdd/sfy/Evo-RL/gr00t/src/lerobot/scripts/lerobot_mixture_stats.py
```

This demo is configured for:
- `/mnt/hdd/sfy/piper_pi0.5_pick_cup_valuetest_hil`
- `/mnt/hdd/sfy/record`

## Notes
- Sampling currently uses GR00T-style size normalization (`p_i ~ w_i / dataset_size_i`), so smaller datasets can get higher sampling probability.
- This is still staged under `gr00t/`; next step is wiring into main Evo-RL `src/lerobot/datasets/factory.py` and train config.
