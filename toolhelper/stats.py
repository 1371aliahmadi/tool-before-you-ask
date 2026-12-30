"""95% intervals by bootstrap: draw the runs again with replacement and look at the spread."""
import numpy as np


def mean_ci(x, seed=0, n=5000):
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(len(x), size=(n, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return x.mean(), lo, hi


def fmt(x, digits=2):
    return "{:.{d}f} [{:.{d}f}, {:.{d}f}]".format(*mean_ci(x), d=digits)


def reliability(conf, right, bins=10):
    """Per confidence bin: mean confidence, share right, count. Plus the expected calibration error."""
    conf, right = np.asarray(conf), np.asarray(right, float)
    which = np.minimum((conf * bins).astype(int), bins - 1)
    rows = [(conf[which == b].mean(), right[which == b].mean(), int((which == b).sum()))
            for b in range(bins) if (which == b).any()]
    ece = sum(n * abs(c - r) for c, r, n in rows) / len(conf)
    return rows, ece
