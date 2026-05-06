from .config import MixtureStageSpec


class MixtureDataset:
    """Scaffold class for mixed iterable dataset."""

    def __init__(self, stage_spec: MixtureStageSpec):
        self.stage_spec = stage_spec
