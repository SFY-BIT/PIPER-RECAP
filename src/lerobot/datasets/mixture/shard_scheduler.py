import numpy as np


def make_sampling_probs(weights: list[float], average_sizes: list[float]) -> np.ndarray:
    """GR00T-like sampling: p_i proportional to w_i / avg_size_i."""
    w = np.asarray(weights, dtype=float)
    s = np.asarray(average_sizes, dtype=float)
    probs = w / np.maximum(s, 1e-8)
    probs = probs / probs.sum()
    return probs
