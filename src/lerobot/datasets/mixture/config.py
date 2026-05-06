from dataclasses import dataclass, field


@dataclass
class MixtureDatasetSpec:
    """Dataset group configuration.

    `dataset_paths` can contain one or more local V3 dataset directories.
    """

    name: str
    dataset_paths: list[str]
    embodiment_tag: str
    mix_ratio: float = 1.0


@dataclass
class MixtureStageSpec:
    """One stage with multiple dataset groups."""

    stage_name: str
    datasets: list[MixtureDatasetSpec] = field(default_factory=list)


@dataclass
class SamplerConfig:
    """Sampling controls for mixed datasets."""

    seed: int = 42
    num_samples_per_epoch: int = 1024
