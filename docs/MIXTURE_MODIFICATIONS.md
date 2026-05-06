# Evo-RL Mixture Dataset Modifications — Based on Isaac-GR00T

## Overview

This document describes the modifications made to `src/lerobot/datasets/mixture_v3.py` and `src/lerobot/datasets/factory.py` in the Evo-RL codebase, referencing the **Isaac-GR00T** mixed-normalization architecture.

The goal is to enable **weighted mixture loading** of multiple local V3 datasets for both **Value Model training** and **Policy training** in the Evo-RL pipeline.

---

## Modified Files

| File | Change |
|------|--------|
| `src/lerobot/datasets/mixture_v3.py` | Full rewrite of `MixtureLeRobotDataset` |
| `src/lerobot/datasets/factory.py` | Updated weight calculation for GR00T-style sampling |

---

## Change 1: `MixtureLeRobotDataset` — Unified `hf_dataset` and `meta`

### Problem Before

- `MixtureLeRobotDataset` did not expose an `hf_dataset` attribute, causing `build_training_raw_batch_hook` (used by `Pistar06Policy` value model) to crash with `AttributeError`.
- `meta.episodes` only contained the **first** source dataset's episodes — other sources were invisible to the value model.
- `meta.tasks` only contained the first source's task table.
- `__getitem__` returned original (un-remapped) `episode_index` / `task_index` / `index`, making them inconsistent across sources.

### Solution

**Index remapping**: Each source dataset's `episode_index`, `task_index`, and absolute `index` are offset to avoid collisions:

```
Source 0 (piper):  ep_offset=0,    task_offset=0,   idx_offset=0
Source 1 (record): ep_offset=100,  task_offset=2,   idx_offset=56877
```

**New attributes added**:

| Attribute | Type | Description |
|-----------|------|-------------|
| `hf_dataset` | `datasets.Dataset` | Lazy-built concatenated HF Dataset with remapped indices |
| `meta.episodes` | `datasets.Dataset` | Concatenated episode metadata from all sources |
| `meta.tasks` | `pd.DataFrame` | Merged task table with remapped indices |
| `meta.info` | `dict` | Synthetic `info.json` aggregating all sources |
| `meta.stats` | `dict` | GR00T-style weighted-merge statistics (existing, unchanged logic) |
| `_episode_offsets` | `list[int]` | Cumulative episode count before each source |
| `_task_offsets` | `list[int]` | Cumulative task count before each source |
| `_index_offsets` | `list[int]` | Cumulative frame count before each source |

**New helper functions**:

- `merge_episodes_across_sources()` — concatenates episode datasets with remapped indices
- `merge_tasks_across_sources()` — merges task DataFrames with remapped indices
- `_build_unified_info()` — creates synthetic `info.json` from all sources

**`__getitem__` update**: Now remaps `episode_index`, `task_index`, and `index` in returned samples to be consistent with the unified `hf_dataset`.

**Feature compatibility check**: Validates that all source datasets have identical feature schemas at construction time.

---

## Change 2: `factory.py` — GR00T-Style Weight Calculation

### Problem Before

```python
weight = float(item.get("weight", 1.0))  # raw mix_ratio
```

With the MixtureLeRobotDataset sampling formula `p_i ∝ weight_i / num_frames_i`, a raw mix_ratio of 1.0 for both datasets meant:
- piper (56877 frames): prob ≈ 0.07
- record (4232 frames): prob ≈ 0.93

The smaller dataset was sampled 13× more often, which is not the GR00T intended behavior.

### Solution (Referencing Isaac-GR00T `DatasetFactory.build`)

In Isaac-GR00T, within a dataset group:
```
weight_i = (num_shards_i / total_shards) × mix_ratio_i
```

For map-style datasets (no shards), the equivalent is:
```
weight_i = mix_ratio_i × num_frames_i
```

This yields `p_i ∝ mix_ratio_i` — **balanced sampling when mix_ratios are equal**.

New factory code:
```python
weight = mix_ratio * float(ds.num_frames)
```

**Result**: With equal `mix_ratio=1.0` for both datasets:
- piper: prob = 0.5
- record: prob = 0.5

The sampling is now **balanced** across datasets regardless of their sizes.

Stats merging uses the same weights, so larger datasets contribute proportionally more to the merged normalization statistics.

---

## Change 3: Stats Merging — Second-Moment Formula

Already present before, but documented here for completeness.

`_merge_stats_entries()` uses the **second-moment formula** (same as Isaac-GR00T `merge_statistics`):

```
Var_combined = Σ(w_i × (σ_i² + μ_i²)) - (Σ(w_i × μ_i))²
```

Per-feature min/max are computed as `min` / `max` across all datasets (conservative bounds).
Per-feature q01/q99 use the same conservative approach when available.

---

## Verification

Run with the two sample datasets:

```python
mixture = MixtureLeRobotDataset(sources=[
    MixtureSource(ds_piper, weight=56877.0),
    MixtureSource(ds_record, weight=4232.0),
])

# Sampling probs: [0.5, 0.5]  ✓ balanced
# hf_dataset: 61109 frames, 110 unique episodes  ✓
# meta.episodes: 110 episodes, consistent indices  ✓
# meta.tasks: 3 tasks, remapped indices  ✓
# meta.stats: 9 common keys merged  ✓
# __getitem__: decoded video + remapped indices  ✓
```

---

## Data Flow — End to End

### Value Model Training (`lerobot-value-train`)

```
MixtureLeRobotDataset
├── hf_dataset  ──→  build_training_raw_batch_hook  ✓  precompute targets
├── meta.episodes  ──→  episode_success / length / tasks  ✓
├── meta.tasks  ──→  task_index → task_name lookup  ✓
└── meta.stats  ──→  processor normalization  ✓
```

### Value Inference (`lerobot-value-infer`)

```
MixtureLeRobotDataset.__getitem__
├── observation.images.*  ✓  decoded video
├── observation.state  ✓
├── action  ✓
├── task  ✓
└── complementary_info.*  ✓  (writes value/advantage/indicator back)
```

### Policy Training (`lerobot-train`)

```
MixtureLeRobotDataset.__getitem__
├── observation.images.*  ✓  decoded video
├── observation.state  ✓
├── action  ✓
├── task  ✓  → ACP hook modifies with indicator tag
├── complementary_info.acp_indicator_<TAG>  ✓
└── meta.stats  ✓  normalization
```

---

## Notes

1. **Features must be identical** across all source datasets. The constructor validates this.
2. **Delta timestamps** are disabled for mixture datasets (`delta_timestamps=None`).
3. **Episode-aware sampler** is disabled (`disable_episode_sampler=True`) because episode boundaries are not contiguous across sources.
4. **Video decoding** is handled by individual `LeRobotDataset.__getitem__` delegation — the mixture does not duplicate video loading logic.
5. The GR00T-style stats merging is "mixed normalization" — same-embodiment datasets share merged stats, but the architecture supports adding per-embodiment grouping in the future (referencing `StateActionProcessor.set_statistics()` in Isaac-GR00T).
