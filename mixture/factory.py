from .config import MixtureStageSpec
from .mixture_dataset import MixtureDataset


def build_mixture_dataset(stage_spec: MixtureStageSpec) -> MixtureDataset:
    """Build a MixtureDataset from a stage spec.

    NOTE: scaffold only; implementation will be wired to Evo-RL v3 dataset classes.
    """
    return MixtureDataset(stage_spec=stage_spec)
