#!/usr/bin/env python

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from datasets import Dataset, concatenate_datasets

from lerobot.datasets.lerobot_dataset import LeRobotDataset

logger = logging.getLogger(__name__)


def _merge_stats_entries(stats_entries: list[dict], weights: list[float]) -> dict:
    """GR00T-style weighted stats merge using second-moment formula.

    Var = E[x^2] - E[x]^2  where E[x^2] = sum(w_i * (std_i^2 + mean_i^2)).
    """
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()

    means = [np.asarray(s["mean"], dtype=float) for s in stats_entries]
    stds = [np.asarray(s["std"], dtype=float) for s in stats_entries]
    mins = [np.asarray(s["min"], dtype=float) for s in stats_entries]
    maxs = [np.asarray(s["max"], dtype=float) for s in stats_entries]

    mean = np.zeros_like(means[0], dtype=float)
    ex2 = np.zeros_like(means[0], dtype=float)
    for wi, mu, sigma in zip(w, means, stds, strict=True):
        mean += wi * mu
        ex2 += wi * (sigma**2 + mu**2)
    var = np.maximum(0.0, ex2 - mean**2)

    out = {
        "mean": mean.tolist(),
        "std": np.sqrt(var).tolist(),
        "min": np.min(np.stack(mins, axis=0), axis=0).tolist(),
        "max": np.max(np.stack(maxs, axis=0), axis=0).tolist(),
    }

    if all("q01" in s for s in stats_entries):
        out["q01"] = np.min(np.stack([np.asarray(s["q01"], dtype=float) for s in stats_entries]), axis=0).tolist()
    if all("q99" in s for s in stats_entries):
        out["q99"] = np.max(np.stack([np.asarray(s["q99"], dtype=float) for s in stats_entries]), axis=0).tolist()
    if all("count" in s for s in stats_entries):
        total_count = 0.0
        for s in stats_entries:
            total_count += float(np.asarray(s["count"]).reshape(-1)[0])
        out["count"] = [int(total_count)]

    return out


def merge_dataset_stats(datasets: list[LeRobotDataset], weights: list[float]) -> dict:
    """Merge stats across datasets keeping only common feature keys."""
    common_keys = set(datasets[0].meta.stats.keys())
    for ds in datasets[1:]:
        common_keys &= set(ds.meta.stats.keys())

    merged = {}
    for k in sorted(common_keys):
        entries = [ds.meta.stats[k] for ds in datasets]
        if not all(isinstance(e, dict) for e in entries):
            continue
        if not all(all(req in e for req in ("mean", "std", "min", "max")) for e in entries):
            continue
        merged[k] = _merge_stats_entries(entries, weights)
    return merged


def _remap_task_index(col: pa.ChunkedArray, task_remap: dict[int, int]) -> pa.ChunkedArray:
    """Replace each value in *col* according to *task_remap*."""
    for old_val, new_val in task_remap.items():
        if old_val != new_val:
            col = pc.if_else(pc.equal(col, old_val), new_val, col)
    return col


def merge_episodes_across_sources(
    sources: list[MixtureSource],
    episode_offsets: list[int],
    index_offsets: list[int],
) -> Dataset:
    """Concatenate episode metadata from all sources with remapped indices.

    Episode-level fields (episode_index, dataset_from/to_index) are offset
    so they are unique across the merged dataset.
    """
    all_parts: list[Dataset] = []
    for i, s in enumerate(sources):
        ep_ds = s.dataset.meta.episodes
        ep_table = ep_ds.data
        ep_off = episode_offsets[i]
        idx_off = index_offsets[i]

        new_cols = {}
        for col_name in ep_table.column_names:
            col = ep_table.column(col_name)
            if col_name == "episode_index":
                new_cols[col_name] = pc.add(col, ep_off)
            elif col_name in ("dataset_from_index", "dataset_to_index"):
                new_cols[col_name] = pc.add(col, idx_off)
            else:
                new_cols[col_name] = col

        all_parts.append(Dataset(pa.table(new_cols)))

    if len(all_parts) == 1:
        return all_parts[0]
    return concatenate_datasets(all_parts)


def merge_tasks_across_sources(
    sources: list[MixtureSource],
    task_offsets: list[int],
) -> tuple["pd.DataFrame", dict[int, int]]:
    """Merge task tables from all sources with remapped task_index.

    When the same task name appears in multiple sources, the first
    occurrence (lowest remapped task_index) is kept; later duplicates
    are dropped.  Returns the merged tasks DataFrame and a dict mapping
    every remapped task_index to the canonical (deduplicated) task_index.
    """
    import pandas as pd

    all_parts: list[pd.DataFrame] = []
    for i, s in enumerate(sources):
        task_df = s.dataset.meta.tasks.copy()
        task_df["task_index"] = task_df["task_index"] + task_offsets[i]
        all_parts.append(task_df)

    merged = pd.concat(all_parts)

    # Build remapping: duplicate task_name -> canonical (first) task_index.
    task_remap: dict[int, int] = {}
    name_to_canonical: dict[str, int] = {}
    for row_idx, row in merged.iterrows():
        ti = int(row["task_index"])
        if row_idx not in name_to_canonical:
            name_to_canonical[row_idx] = ti
            task_remap[ti] = ti  # first occurrence maps to itself
        else:
            task_remap[ti] = name_to_canonical[row_idx]

    # Drop duplicate task names, keeping the first occurrence.
    merged = merged[~merged.index.duplicated(keep="first")]
    return merged, task_remap


def _build_unified_info(sources: list[MixtureSource]) -> dict:
    """Create a synthetic info.json from all source datasets."""
    first = sources[0].dataset.meta.info
    info = {
        "codebase_version": first.get("codebase_version", "v3.0"),
        "robot_type": first.get("robot_type", "unknown"),
        "total_episodes": int(sum(s.dataset.num_episodes for s in sources)),
        "total_frames": int(sum(s.dataset.num_frames for s in sources)),
        "total_tasks": int(sum(s.dataset.meta.total_tasks for s in sources)),
        "chunks_size": first.get("chunks_size", 1000),
        "data_files_size_in_mb": first.get("data_files_size_in_mb", 100),
        "video_files_size_in_mb": first.get("video_files_size_in_mb", 200),
        "fps": first.get("fps", 30),
        "splits": {"train": f"0:{int(sum(s.dataset.num_episodes for s in sources))}"},
        "data_path": first.get("data_path", "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"),
        "video_path": first.get("video_path", "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"),
        "features": copy.deepcopy(first.get("features", {})),
    }
    return info


@dataclass
class MixtureSource:
    dataset: LeRobotDataset
    weight: float


class MixtureLeRobotDataset(torch.utils.data.Dataset):
    """Map-style mixed dataset for local V3 datasets.

    Sampling is weighted at read-time; each __getitem__ picks a source dataset by
    normalized (weight / num_frames) probability then samples a random local index.

    Provides a unified :attr:`hf_dataset` view (with remapped episode / task / index
    columns) so that value-model target-computation hooks can read all frames
    across all source datasets in one pass.
    """

    def __init__(self, sources: list[MixtureSource], seed: int = 42):
        if len(sources) == 0:
            raise ValueError("sources must not be empty")
        self.sources = sources
        self.rng = np.random.default_rng(seed)

        # ---- validate feature compatibility ---------------------------------
        # Only compare "canonical" features from info.json; skip dynamically
        # added columns such as complementary_info.value_r1 (written by value infer).
        def _canonical_features(ds) -> set[str]:
            return {
                k
                for k in ds.meta.features
                if not k.startswith("complementary_info.")
            }

        _first_cols = _canonical_features(sources[0].dataset)
        for i, s in enumerate(sources[1:], start=1):
            _cols = _canonical_features(s.dataset)
            if _cols != _first_cols:
                _only_first = _first_cols - _cols
                _only_this = _cols - _first_cols
                raise ValueError(
                    f"Feature mismatch in source {i} ({s.dataset.meta.robot_type}): "
                    f"missing_from_source={sorted(_only_first) if _only_first else '[]'}, "
                    f"extra_in_source={sorted(_only_this) if _only_this else '[]'}. "
                    f"All mixture datasets must share identical core feature schemas."
                )

        # ---- index remapping offsets -----------------------------------------
        self._episode_offsets: list[int] = []
        self._task_offsets: list[int] = []
        self._index_offsets: list[int] = []
        ep_off = 0
        task_off = 0
        idx_off = 0
        for s in self.sources:
            self._episode_offsets.append(ep_off)
            self._task_offsets.append(task_off)
            self._index_offsets.append(idx_off)
            ep_off += s.dataset.num_episodes
            task_off += s.dataset.meta.total_tasks
            idx_off += s.dataset.num_frames

        # ---- sampling probabilities (GR00T-style) ----------------------------
        # p_i ∝ weight_i / num_frames_i
        avg_sizes = np.array([max(1, s.dataset.num_frames) for s in self.sources], dtype=float)
        raw_weights = np.array([s.weight for s in self.sources], dtype=float)
        probs = raw_weights / avg_sizes
        probs = probs / probs.sum()
        self._sampling_probs = probs

        self.num_frames = int(sum(s.dataset.num_frames for s in self.sources))
        self.num_episodes = int(sum(s.dataset.num_episodes for s in self.sources))
        self.episodes = None  # not used; disable_episode_sampler is True

        # ---- merged metadata ------------------------------------------------
        weights_for_stats = [s.weight for s in self.sources]
        merged_stats = merge_dataset_stats(
            [s.dataset for s in self.sources], weights_for_stats
        )
        merged_episodes = merge_episodes_across_sources(
            self.sources, self._episode_offsets, self._index_offsets
        )
        merged_tasks, self._task_remap = merge_tasks_across_sources(
            self.sources, self._task_offsets
        )
        merged_info = _build_unified_info(self.sources)

        # Use metadata shell from first dataset and override with merged data.
        self.meta = copy.copy(self.sources[0].dataset.meta)
        self.meta.stats = merged_stats
        self.meta.episodes = merged_episodes
        self.meta.tasks = merged_tasks
        self.meta.info = merged_info

        # signal trainer to skip episode-aware sampler
        self.disable_episode_sampler = True

        # lazy-built unified hf_dataset for value-model hooks
        self._unified_hf_dataset: Dataset | None = None

    # ------------------------------------------------------------------
    # hf_dataset – unified view across all source datasets
    # ------------------------------------------------------------------
    @property
    def hf_dataset(self) -> Dataset:
        """Lazy-built concatenated HF Dataset with remapped indices."""
        if self._unified_hf_dataset is None:
            self._build_unified_hf_dataset()
        return self._unified_hf_dataset  # type: ignore[return-value]

    def _build_unified_hf_dataset(self) -> None:
        """Concatenate the hf_dataset of each source with remapped columns."""
        remapped_parts: list[Dataset] = []
        for i, s in enumerate(self.sources):
            ds = s.dataset
            ds._ensure_hf_dataset_loaded()
            table = ds.hf_dataset.data

            ep_off = self._episode_offsets[i]
            task_off = self._task_offsets[i]
            idx_off = self._index_offsets[i]

            new_cols = {}
            for col_name in table.column_names:
                col = table.column(col_name)
                if col_name == "episode_index":
                    new_cols[col_name] = pc.add(col, ep_off)
                elif col_name == "task_index":
                    # offset then remap to canonical (dedup) task_index
                    col = pc.add(col, task_off)
                    if self._task_remap:
                        new_cols[col_name] = _remap_task_index(col, self._task_remap)
                    else:
                        new_cols[col_name] = col
                elif col_name == "index":
                    new_cols[col_name] = pc.add(col, idx_off)
                else:
                    new_cols[col_name] = col

            remapped_parts.append(Dataset(pa.table(new_cols)))

        # Align columns across sources (value-infer may add columns to some
        # datasets but not others).  Missing columns are filled with zeros.
        if len(remapped_parts) > 1:
            all_columns: set[str] = set()
            for part in remapped_parts:
                all_columns.update(part.column_names)
            aligned_parts: list[Dataset] = []
            for part in remapped_parts:
                missing = all_columns - set(part.column_names)
                if missing:
                    table = part.data
                    cols = {col_name: table.column(col_name) for col_name in table.column_names}
                    for col_name in sorted(missing):
                        cols[col_name] = pa.chunked_array(
                            [pa.array([0], type=pa.int64())] * len(part),
                        )
                    # Cast zero columns to match the type from the source that has them
                    for col_name in sorted(missing):
                        # Find the type from a source that has this column
                        for other_part in remapped_parts:
                            if col_name in other_part.column_names:
                                ref_type = other_part.data.column(col_name).type
                                if pa.types.is_integer(ref_type):
                                    cols[col_name] = pc.cast(
                                        pa.chunked_array(
                                            [pa.array([0] * len(part), type=pa.int64())]
                                        ),
                                        ref_type,
                                    )
                                elif pa.types.is_floating(ref_type):
                                    cols[col_name] = pc.cast(
                                        pa.chunked_array(
                                            [pa.array([0.0] * len(part), type=pa.float32())]
                                        ),
                                        ref_type,
                                    )
                                else:
                                    # string or other: fill with null
                                    cols[col_name] = pa.chunked_array(
                                        [pa.array([None] * len(part), type=ref_type)]
                                    )
                                break
                    aligned_parts.append(Dataset(pa.table(cols)))
                else:
                    aligned_parts.append(part)
            remapped_parts = aligned_parts

        if len(remapped_parts) == 1:
            self._unified_hf_dataset = remapped_parts[0]
        else:
            self._unified_hf_dataset = concatenate_datasets(remapped_parts)

        logger.info(
            "Built unified hf_dataset with %d frames across %d source(s).",
            len(self._unified_hf_dataset),
            len(self.sources),
        )

    # ------------------------------------------------------------------
    # features – mirror the first source's features for processor compat
    # ------------------------------------------------------------------
    @property
    def features(self):
        return self.sources[0].dataset.features

    # ------------------------------------------------------------------
    # __len__ / __getitem__
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.num_frames

    def __getitem__(self, idx: int) -> dict:
        """Pick a source by sampling probability then delegate to it.

        Returned ``episode_index``, ``task_index`` and ``index`` are remapped
        so they are consistent with :attr:`hf_dataset` and :attr:`meta`.
        """
        src_idx = int(self.rng.choice(len(self.sources), p=self._sampling_probs))
        src = self.sources[src_idx]
        ds = src.dataset
        local_idx = int(self.rng.integers(0, ds.num_frames))
        sample = ds[local_idx]

        # remap indices into unified space
        if "episode_index" in sample:
            sample["episode_index"] = sample["episode_index"] + self._episode_offsets[src_idx]
        if "task_index" in sample:
            sample["task_index"] = sample["task_index"] + self._task_offsets[src_idx]
        if "index" in sample:
            sample["index"] = sample["index"] + self._index_offsets[src_idx]

        sample["dataset_index"] = torch.tensor(src_idx, dtype=torch.int64)
        return sample
