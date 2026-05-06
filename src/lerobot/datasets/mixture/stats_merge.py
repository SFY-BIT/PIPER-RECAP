import numpy as np


def merge_mean_std(
    means: list[np.ndarray], stds: list[np.ndarray], weights: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted merge of mean/std using second moment.

    Var = E[x^2] - E[x]^2, where E[x^2] = sum(w_i * (std_i^2 + mean_i^2)).
    """
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()

    weighted_mean = np.zeros_like(means[0], dtype=float)
    weighted_sq = np.zeros_like(means[0], dtype=float)

    for wi, mu, sigma in zip(w, means, stds, strict=True):
        weighted_mean += wi * mu
        weighted_sq += wi * (sigma**2 + mu**2)

    variance = np.maximum(0.0, weighted_sq - weighted_mean**2)
    return weighted_mean, np.sqrt(variance)


def merge_stats_entries(stats_entries: list[dict], weights: list[float]) -> dict:
    """Merge one feature's stats across datasets.

    Expects keys: mean/std/min/max and optionally q01/q99/count.
    """
    means = [np.asarray(s["mean"], dtype=float) for s in stats_entries]
    stds = [np.asarray(s["std"], dtype=float) for s in stats_entries]
    mins = [np.asarray(s["min"], dtype=float) for s in stats_entries]
    maxs = [np.asarray(s["max"], dtype=float) for s in stats_entries]

    merged_mean, merged_std = merge_mean_std(means, stds, weights)

    out = {
        "mean": merged_mean.tolist(),
        "std": merged_std.tolist(),
        "min": np.min(np.stack(mins, axis=0), axis=0).tolist(),
        "max": np.max(np.stack(maxs, axis=0), axis=0).tolist(),
    }

    if all("q01" in s for s in stats_entries):
        q01s = [np.asarray(s["q01"], dtype=float) for s in stats_entries]
        out["q01"] = np.min(np.stack(q01s, axis=0), axis=0).tolist()

    if all("q99" in s for s in stats_entries):
        q99s = [np.asarray(s["q99"], dtype=float) for s in stats_entries]
        out["q99"] = np.max(np.stack(q99s, axis=0), axis=0).tolist()

    # Keep rough count for visibility only.
    if all("count" in s for s in stats_entries):
        counts = [float(np.asarray(s["count"]).reshape(-1)[0]) for s in stats_entries]
        out["count"] = [int(sum(counts))]

    return out
