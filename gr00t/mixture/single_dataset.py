class SingleDataset:
    """Adapter wrapper for one physical v3 dataset path.

    Planned responsibilities:
    - expose dataset length
    - expose shard lengths
    - expose per-dataset stats
    """

    def __init__(self, dataset_path: str, embodiment_tag: str):
        self.dataset_path = dataset_path
        self.embodiment_tag = embodiment_tag
