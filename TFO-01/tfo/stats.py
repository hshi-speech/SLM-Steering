import numpy as np
from scipy.stats import binomtest


def mcnemar_exact(b, c):
    """b = only method A right, c = only method B right."""
    n = b + c
    if n == 0: return 1.0
    return float(binomtest(b, n, 0.5).pvalue)


def cluster_bootstrap_diff(x, y, clusters, n_boot=10000, seed=0):
    """x, y: per-item scores (n,), clusters: (n,) ids. Paired cluster bootstrap of mean(y) - mean(x). Returns (diff, lo, hi, boot array)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    uniq, inv = np.unique(np.asarray(clusters), return_inverse=True)
    C = len(uniq)
    sx = np.bincount(inv, weights=x, minlength=C); sy = np.bincount(inv, weights=y, minlength=C); sn = np.bincount(inv, minlength=C).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, C, size=(n_boot, C))
    bx = sx[idx].sum(1); by = sy[idx].sum(1); bn = sn[idx].sum(1)
    boot = (by - bx) / bn
    return float(y.mean() - x.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), boot


def cluster_bootstrap_mean(x, clusters, n_boot=10000, seed=0):
    x = np.asarray(x, float)
    uniq, inv = np.unique(np.asarray(clusters), return_inverse=True); C = len(uniq)
    sx = np.bincount(inv, weights=x, minlength=C); sn = np.bincount(inv, minlength=C).astype(float)
    rng = np.random.default_rng(seed); idx = rng.integers(0, C, size=(n_boot, C))
    boot = sx[idx].sum(1) / sn[idx].sum(1)
    return float(x.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
