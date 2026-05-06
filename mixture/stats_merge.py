import numpy as np


def merge_mean_std(means: list[np.ndarray], stds: list[np.ndarray], weights: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Weighted merge of mean/std using second-moment formula."""
    w = np.array(weights, dtype=float)
    w = w / w.sum()

    weighted_mean = np.zeros_like(means[0], dtype=float)
    weighted_sq = np.zeros_like(means[0], dtype=float)
    for wi, mu, sigma in zip(w, means, stds, strict=True):
        weighted_mean += wi * mu
        weighted_sq += wi * (sigma**2 + mu**2)

    var = np.maximum(0.0, weighted_sq - weighted_mean**2)
    return weighted_mean, np.sqrt(var)
