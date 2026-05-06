import numpy as np


def make_sampling_probs(weights: list[float], average_shard_sizes: list[float]) -> np.ndarray:
    """GR00T-like normalized probs: p_i ~ w_i / avg_shard_size_i."""
    probs = np.array([w / s for w, s in zip(weights, average_shard_sizes, strict=True)], dtype=float)
    probs = probs / probs.sum()
    return probs
