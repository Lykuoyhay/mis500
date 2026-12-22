"""Metrics and statistics helpers."""
import numpy as np
from scipy import stats


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def ci95(x):
    """Half-width of the 95% t confidence interval of the mean."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
