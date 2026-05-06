from dataclasses import dataclass, field


@dataclass
class MixtureDatasetSpec:
    """One dataset group in a mixture plan."""

    name: str
    dataset_paths: list[str]
    embodiment_tag: str
    mix_ratio: float = 1.0


@dataclass
class MixtureStageSpec:
    """One training stage with potentially different dataset ratios."""

    stage_name: str
    datasets: list[MixtureDatasetSpec] = field(default_factory=list)
