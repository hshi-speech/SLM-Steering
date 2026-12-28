"""Paired cluster bootstrap, cluster sign-flip randomisation test, Holm correction, McNemar."""
import numpy as np
from scipy.stats import binomtest


def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else float(binomtest(b, n, 0.5).pvalue)


def _cluster_sums(x, y, clusters):
    x = np.asarray(x, float); y = np.asarray(y, float)
    uniq, inv = np.unique(np.asarray(clusters), return_inverse=True); C = len(uniq)
    sx = np.bincount(inv, weights=x, minlength=C); sy = np.bincount(inv, weights=y, minlength=C); sn = np.bincount(inv, minlength=C).astype(float)
    return sx, sy, sn


def cluster_bootstrap_diff(x, y, clusters, n_boot=10000, seed=0):
    """Paired cluster bootstrap of mean(y) - mean(x) over per-item scores x, y with cluster ids. Returns (diff, lo, hi)."""
    sx, sy, sn = _cluster_sums(x, y, clusters); C = len(sn)
    rng = np.random.default_rng(seed); idx = rng.integers(0, C, size=(n_boot, C))
    boot = (sy[idx].sum(1) - sx[idx].sum(1)) / sn[idx].sum(1)
    return float(np.mean(y) - np.mean(x)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def cluster_signflip_p(x, y, clusters, n_perm=10000, seed=1):
    """Two-sided randomisation p-value for mean(y - x) = 0, flipping the sign of whole clusters' paired differences."""
    sx, sy, sn = _cluster_sums(x, y, clusters); d = sy - sx; C = len(d); N = sn.sum()
    obs = d.sum() / N
    rng = np.random.default_rng(seed); signs = rng.choice([-1.0, 1.0], size=(n_perm, C))
    null = (signs @ d) / N
    return float((np.abs(null) >= abs(obs) - 1e-12).mean() * (1.0) if n_perm else 1.0), float(obs)


def holm(pvals):
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p); adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj.tolist()


def cluster_bootstrap_mean(x, clusters, n_boot=10000, seed=0):
    x = np.asarray(x, float); uniq, inv = np.unique(np.asarray(clusters), return_inverse=True); C = len(uniq)
    sx = np.bincount(inv, weights=x, minlength=C); sn = np.bincount(inv, minlength=C).astype(float)
    rng = np.random.default_rng(seed); idx = rng.integers(0, C, size=(n_boot, C))
    boot = sx[idx].sum(1) / sn[idx].sum(1)
    return float(x.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
