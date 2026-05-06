import json
from pathlib import Path

import pandas as pd


class SingleDataset:
    """Minimal V3 local dataset adapter for mixture loading."""

    def __init__(self, dataset_path: str, embodiment_tag: str):
        self.dataset_path = Path(dataset_path)
        self.embodiment_tag = embodiment_tag

        info_path = self.dataset_path / "meta" / "info.json"
        stats_path = self.dataset_path / "meta" / "stats.json"
        episodes_meta_path = self.dataset_path / "meta" / "episodes" / "chunk-000" / "file-000.parquet"

        if not info_path.exists():
            raise FileNotFoundError(f"Missing info.json: {info_path}")
        if not stats_path.exists():
            raise FileNotFoundError(f"Missing stats.json: {stats_path}")
        if not episodes_meta_path.exists():
            raise FileNotFoundError(f"Missing episodes parquet: {episodes_meta_path}")

        self.info = json.loads(info_path.read_text())
        self.stats = json.loads(stats_path.read_text())

        self.data_files = sorted((self.dataset_path / "data").glob("chunk-*/file-*.parquet"))
        if not self.data_files:
            raise FileNotFoundError(f"No parquet data files under {self.dataset_path / 'data'}")

        self.episodes_df = pd.read_parquet(episodes_meta_path)

        self.total_frames = int(self.info.get("total_frames", 0))
        if self.total_frames <= 0:
            self.total_frames = int(self.episodes_df["length"].sum())

    def get_dataset_statistics(self) -> dict:
        return self.stats

    def get_episode_success_counts(self) -> dict[str, int]:
        if "episode_success" not in self.episodes_df.columns:
            return {"unknown": int(len(self.episodes_df))}
        counts = self.episodes_df["episode_success"].fillna("unknown").value_counts().to_dict()
        return {str(k): int(v) for k, v in counts.items()}

    def sample_row(self, rng) -> dict:
        """Sample one row from one randomly selected parquet file."""
        file_idx = int(rng.integers(0, len(self.data_files)))
        df = pd.read_parquet(self.data_files[file_idx])
        row_idx = int(rng.integers(0, len(df)))
        row = df.iloc[row_idx].to_dict()
        row["_dataset_path"] = str(self.dataset_path)
        return row
