from __future__ import annotations

from dataclasses import asdict

import numpy as np

from .config import MixtureStageSpec, SamplerConfig
from .shard_scheduler import make_sampling_probs
from .single_dataset import SingleDataset
from .stats_merge import merge_stats_entries


class MixtureDataset:
    """Minimal mixed dataset for local V3 datasets.

    This class is for staging and validation before wiring into the main Evo-RL
    training dataloader.
    """

    def __init__(
        self,
        stage_spec: MixtureStageSpec,
        datasets: list[SingleDataset],
        base_weights: list[float],
        sampler_cfg: SamplerConfig | None = None,
    ):
        self.stage_spec = stage_spec
        self.datasets = datasets
        self.base_weights = base_weights
        self.sampler_cfg = sampler_cfg or SamplerConfig()

        self.rng = np.random.default_rng(self.sampler_cfg.seed)
        avg_sizes = [float(ds.total_frames) for ds in self.datasets]
        self.sampling_probs = make_sampling_probs(self.base_weights, avg_sizes)

        self.merged_stats = self._merge_stats()

    def _merge_stats(self) -> dict:
        """Merge feature stats across all datasets by weights."""
        keys = set(self.datasets[0].stats.keys())
        for ds in self.datasets[1:]:
            keys = keys.intersection(set(ds.stats.keys()))

        merged = {}
        for key in sorted(keys):
            entries = [ds.stats[key] for ds in self.datasets]
            if not all(isinstance(e, dict) for e in entries):
                continue
            required = {"mean", "std", "min", "max"}
            if not all(required.issubset(set(e.keys())) for e in entries):
                continue
            merged[key] = merge_stats_entries(entries, self.base_weights)
        return merged

    def sample(self) -> dict:
        """Sample one training row based on mixture probabilities."""
        ds_idx = int(self.rng.choice(len(self.datasets), p=self.sampling_probs))
        row = self.datasets[ds_idx].sample_row(self.rng)
        row["_mixture_dataset_index"] = ds_idx
        row["_mixture_dataset_name"] = self.stage_spec.datasets[ds_idx].name
        return row

    def summary(self) -> dict:
        groups = []
        for i, (spec, ds, p) in enumerate(
            zip(self.stage_spec.datasets, self.datasets, self.sampling_probs, strict=True)
        ):
            groups.append(
                {
                    "index": i,
                    "name": spec.name,
                    "dataset_path": str(ds.dataset_path),
                    "mix_ratio": spec.mix_ratio,
                    "total_frames": ds.total_frames,
                    "sampling_prob": float(p),
                    "episode_success_counts": ds.get_episode_success_counts(),
                }
            )
        return {
            "stage": self.stage_spec.stage_name,
            "sampler": asdict(self.sampler_cfg),
            "groups": groups,
            "merged_stats_keys": sorted(self.merged_stats.keys()),
        }
