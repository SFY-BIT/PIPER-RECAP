#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
from pathlib import Path
from pprint import pformat

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.lerobot_dataset import (
    LeRobotDataset,
    LeRobotDatasetMetadata,
    MultiLeRobotDataset,
)
from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset
from lerobot.datasets.transforms import ImageTransforms
from lerobot.datasets.mixture_v3 import MixtureLeRobotDataset, MixtureSource
from lerobot.utils.constants import ACTION, OBS_PREFIX, REWARD

IMAGENET_STATS = {
    "mean": [[[0.485]], [[0.456]], [[0.406]]],  # (c,1,1)
    "std": [[[0.229]], [[0.224]], [[0.225]]],  # (c,1,1)
}


def resolve_delta_timestamps(
    cfg: PreTrainedConfig, ds_meta: LeRobotDatasetMetadata
) -> dict[str, list] | None:
    """Resolves delta_timestamps by reading from the 'delta_indices' properties of the PreTrainedConfig.

    Args:
        cfg (PreTrainedConfig): The PreTrainedConfig to read delta_indices from.
        ds_meta (LeRobotDatasetMetadata): The dataset from which features and fps are used to build
            delta_timestamps against.

    Returns:
        dict[str, list] | None: A dictionary of delta_timestamps, e.g.:
            {
                "observation.state": [-0.04, -0.02, 0]
                "observation.action": [-0.02, 0, 0.02]
            }
            returns `None` if the resulting dict is empty.
    """
    delta_timestamps = {}
    for key in ds_meta.features:
        if key == REWARD and cfg.reward_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.reward_delta_indices]
        if key == ACTION and cfg.action_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.action_delta_indices]
        if key.startswith(OBS_PREFIX) and cfg.observation_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.observation_delta_indices]

    if len(delta_timestamps) == 0:
        delta_timestamps = None

    return delta_timestamps


def _resolve_mix_ratios(
    raw_weights: list[float | str],
    local_datasets: list[LeRobotDataset],
) -> list[float]:
    """Resolve per-dataset mix_ratios, supporting ``"auto"`` strategy.

    Strategy rules (weighted by recency):
    - Newest dataset (last element) gets 0.4 mix_ratio.
    - Remaining datasets evenly split 0.6.

    When all weights are explicit floats, they are returned as-is (after
    normalisation so they sum to 1.0).

    Parameters
    ----------
    raw_weights :
        Values from the ``"weight"`` key in ``mixture_datasets`` items.
        A string ``"auto"`` or ``"newest=0.4"`` triggers the auto strategy;
        ``"newest=X"`` uses X as the newest-dataset share.
    local_datasets :
        Already-constructed LeRobotDataset instances (used for logging).
    """
    # Detect auto mode
    has_auto = any(isinstance(w, str) for w in raw_weights)

    if not has_auto:
        # All explicit floats — just normalise to sum=1.0
        total = sum(float(w) for w in raw_weights)
        if total <= 0:
            raise ValueError("Sum of mixture dataset weights must be > 0.")
        return [float(w) / total for w in raw_weights]

    # --- auto mode -----------------------------------------------------------
    newest_share = 0.4
    for w in raw_weights:
        if isinstance(w, str) and w.startswith("newest="):
            try:
                newest_share = float(w.split("=", 1)[1])
            except ValueError:
                raise ValueError(f"Invalid auto-weight format: '{w}'. Use 'newest=0.4'.")

    n = len(local_datasets)
    if n < 2:
        return [1.0]

    rest_share = 1.0 - newest_share
    if rest_share < 0:
        raise ValueError(f"newest_share ({newest_share}) must be <= 1.0.")
    rest_each = rest_share / (n - 1) if n > 1 else 0.0

    mix_ratios: list[float] = []
    for i in range(n - 1):
        mix_ratios.append(rest_each)
    mix_ratios.append(newest_share)  # last = newest

    logging.info(
        "Auto mix_ratios (newest=%.2f): %s",
        newest_share,
        {ds.meta.robot_type: round(mr, 4) for ds, mr in zip(local_datasets, mix_ratios)},
    )
    return mix_ratios


def make_dataset(cfg: TrainPipelineConfig) -> LeRobotDataset | MultiLeRobotDataset:
    """Handles the logic of setting up delta timestamps and image transforms before creating a dataset.

    Args:
        cfg (TrainPipelineConfig): A TrainPipelineConfig config which contains a DatasetConfig and a PreTrainedConfig.

    Raises:
        NotImplementedError: The MultiLeRobotDataset is currently deactivated.

    Returns:
        LeRobotDataset | MultiLeRobotDataset
    """
    image_transforms = (
        ImageTransforms(cfg.dataset.image_transforms) if cfg.dataset.image_transforms.enable else None
    )

    if cfg.dataset.mixture_datasets:
        sources: list[MixtureSource] = []
        # First pass: create all LeRobotDataset instances to know their sizes.
        local_datasets: list[LeRobotDataset] = []
        raw_weights: list[float | str] = []
        # Resolve delta_timestamps once from the first source so the model
        # receives multi-step action chunks (required by Pi0.5 / GR00T policies).
        first_path = cfg.dataset.mixture_datasets[0]["path"]
        first_meta = LeRobotDatasetMetadata(
            f"local/{Path(first_path).name}", root=first_path, revision=cfg.dataset.revision
        )
        delta_timestamps = resolve_delta_timestamps(cfg.policy, first_meta)
        del first_meta  # free memory before creating real datasets
        for item in cfg.dataset.mixture_datasets:
            if "path" not in item:
                raise ValueError("Each mixture dataset item must include a 'path' key.")
            ds_path = item["path"]
            raw_weights.append(item.get("weight", 1.0))
            local_ds = LeRobotDataset(
                repo_id=f"local/{ds_path.split('/')[-1]}",
                root=ds_path,
                episodes=cfg.dataset.episodes,
                delta_timestamps=delta_timestamps,
                image_transforms=image_transforms,
                revision=cfg.dataset.revision,
                video_backend=cfg.dataset.video_backend,
                tolerance_s=cfg.tolerance_s,
            )
            local_datasets.append(local_ds)

        # Resolve mix_ratios (supports "auto" strategy).
        mix_ratios = _resolve_mix_ratios(raw_weights, local_datasets)

        # Compute GR00T-style weights: weight_i = mix_ratio_i * num_frames_i.
        # This yields sampling probability p_i ∝ mix_ratio_i (balanced when equal),
        # and stats merging proportional to dataset size * mix_ratio.
        for ds, mr in zip(local_datasets, mix_ratios):
            w = mr * float(ds.num_frames)
            sources.append(MixtureSource(dataset=ds, weight=w))

        dataset = MixtureLeRobotDataset(
            sources=sources,
            seed=cfg.seed if cfg.seed is not None else 42,
        )

        logging.info(
            "Built MixtureLeRobotDataset with %d sources, %d total frames.",
            len(sources),
            dataset.num_frames,
        )
        logging.info(
            "Mix ratios: %s",
            {ds.meta.robot_type: round(mr, 4) for ds, mr in zip(local_datasets, mix_ratios)},
        )
    elif isinstance(cfg.dataset.repo_id, str):
        ds_meta = LeRobotDatasetMetadata(
            cfg.dataset.repo_id, root=cfg.dataset.root, revision=cfg.dataset.revision
        )
        delta_timestamps = resolve_delta_timestamps(cfg.policy, ds_meta)
        if not cfg.dataset.streaming:
            dataset = LeRobotDataset(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                episodes=cfg.dataset.episodes,
                delta_timestamps=delta_timestamps,
                image_transforms=image_transforms,
                revision=cfg.dataset.revision,
                video_backend=cfg.dataset.video_backend,
                tolerance_s=cfg.tolerance_s,
            )
        else:
            dataset = StreamingLeRobotDataset(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                episodes=cfg.dataset.episodes,
                delta_timestamps=delta_timestamps,
                image_transforms=image_transforms,
                revision=cfg.dataset.revision,
                max_num_shards=cfg.num_workers,
                tolerance_s=cfg.tolerance_s,
            )
    else:
        raise NotImplementedError("The MultiLeRobotDataset isn't supported for now.")
        dataset = MultiLeRobotDataset(
            cfg.dataset.repo_id,
            # TODO(aliberts): add proper support for multi dataset
            # delta_timestamps=delta_timestamps,
            image_transforms=image_transforms,
            video_backend=cfg.dataset.video_backend,
        )
        logging.info(
            "Multiple datasets were provided. Applied the following index mapping to the provided datasets: "
            f"{pformat(dataset.repo_id_to_index, indent=2)}"
        )

    if cfg.dataset.use_imagenet_stats:
        for key in dataset.meta.camera_keys:
            for stats_type, stats in IMAGENET_STATS.items():
                dataset.meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)

    return dataset
