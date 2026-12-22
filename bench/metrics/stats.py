import numpy as np


def cluster_ci(values, clusters, draws=2000, seed=0):
    """Mean and 95% percentile interval, resampling whole speakers.

    With one cluster there is no between-speaker information, so the interval is
    None instead of a falsely narrow utterance-level one.
    """
    groups = {}
    for v, c in zip(values, clusters):
        groups.setdefault(c, []).append(v)
    mean = float(np.mean(values))
    if len(groups) < 2:
        return mean, None
    sums = np.array([sum(g) for g in groups.values()], float)
    counts = np.array([len(g) for g in groups.values()], float)
    pick = np.random.default_rng(seed).integers(0, len(sums), (draws, len(sums)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    return mean, tuple(float(v) for v in np.percentile(means, [2.5, 97.5]))
