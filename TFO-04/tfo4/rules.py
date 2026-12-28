"""Frozen label-free decision rules and comparators. Every function maps arrays -> row predictions (positions). No answer key anywhere."""
import numpy as np


def rule_main(a, b, rank_b, dS, dL, G, use_rank=True, use_dS=True, use_avg=True, extra=None):
    """Accept b on disagreement iff (rank_b == 2 if use_rank) and (dS > 0 if use_dS) and (dL > G if use_avg) [and extra]. Ties keep a."""
    acc = (a != b)
    if use_rank: acc &= rank_b == 2
    if use_dS: acc &= np.nan_to_num(dS, nan=-np.inf) > 0
    if use_avg: acc &= np.nan_to_num(dL, nan=-np.inf) > G
    if extra is not None: acc &= extra
    return np.where(acc, b, a), acc


def argmax_valid(S, K):
    S = np.array(S, float, copy=True); S[np.arange(8)[None] >= np.asarray(K)[:, None]] = -np.inf; return S.argmax(1)


def avg_logprob(LS_list, K):
    return argmax_valid(np.mean(LS_list, axis=0), K)


def contrast(LS_x, LS_neg, K, alpha=1.0):
    return argmax_valid((1 + alpha) * LS_x - alpha * LS_neg, K)


def pool_vote(A_list, LS_list, K):
    """Majority over paths' argmax positions; ties -> argmax of the pool mean log-softmax restricted to tied positions."""
    A = np.stack(A_list); R = A.shape[1]; mean = np.mean(LS_list, axis=0); out = np.zeros(R, int)
    for i in range(R):
        cnt = np.bincount(A[:, i], minlength=8)[:K[i]]; top = np.flatnonzero(cnt == cnt.max())
        out[i] = top[0] if len(top) == 1 else top[np.argmax(mean[i, top])]
    return out


def equal_flip(a, b, candidates, score, n_flip, rng=None):
    """Flip the n_flip disagreement rows with the largest score (or random if rng given)."""
    idx = np.flatnonzero(candidates)
    if n_flip <= 0 or len(idx) == 0: return a.copy()
    if rng is not None: pick = rng.choice(idx, size=min(n_flip, len(idx)), replace=False)
    else: pick = idx[np.argsort(-score[idx], kind="stable")[:n_flip]]
    out = a.copy(); out[pick] = b[pick]; return out
