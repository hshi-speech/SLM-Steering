"""Training-free intermediate-layer correction rule and its controls. Pure numpy; never sees gold."""
import math
import numpy as np


def window(L, lo=0.5, hi=0.9):
    """0-indexed block indices of the 1-indexed inclusive window [ceil(lo*L), floor(hi*L)]."""
    a = math.ceil(lo * L); b = math.floor(hi * L)
    return np.arange(a - 1, b)


def ranks_per_layer(lens, K):
    """lens: (L, >=K) letter logits for one row. Returns order (L, K) = candidates sorted desc per layer and rank (L, K)."""
    x = np.asarray(lens, dtype=np.float64)[:, :K]
    order = np.argsort(-x, axis=1, kind="stable")
    rank = np.empty_like(order)
    rank[np.arange(x.shape[0])[:, None], order] = np.arange(K)[None]
    return order, rank


def max_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def analyse_row(lens, K, win, min_run=3):
    """Everything the rule and its controls need for one row. lens: (L, >=K)."""
    order, rank = ranks_per_layer(lens, K)
    a = int(order[-1, 0]); b = int(order[-1, 1]) if K > 1 else a
    top1 = order[:, 0]
    top1_w = top1[win]
    n = len(win)
    counts = np.bincount(top1_w, minlength=K)[:K]
    cnt_b = int(counts[b]); run_b = max_run(top1_w == b)
    strict_major = cnt_b * 2 > n
    consec = run_b >= min_run
    main_trig = bool(strict_major and consec)
    # majority vote with ties broken by last-layer rank
    mx = counts.max(); tied = np.flatnonzero(counts == mx)
    mv = int(min(tied, key=lambda c: rank[-1, c]))
    x = np.asarray(lens, dtype=np.float64)
    gap_b_a = (x[:, b] - x[:, a]).tolist()
    margin_last = float(x[-1, a] - x[-1, b])
    return {
        "a": a, "b": b, "K": int(K), "n_window": int(n),
        "top1": top1.astype(int).tolist(), "rank_last": rank[-1].astype(int).tolist(),
        "counts_window": counts.astype(int).tolist(), "cnt_b": cnt_b, "run_b": int(run_b),
        "strict_majority_b": bool(strict_major), "consecutive_b": bool(consec),
        "main": b if main_trig else a, "main_triggered": main_trig,
        "majority_vote": mv, "consecutive_only": b if consec else a, "majority_only": b if strict_major else a,
        "gap_b_minus_a": gap_b_a, "margin_last": margin_last,
    }


def decide_from_trajectory(top1_w, a, b, min_run=3):
    """Apply the main rule to an arbitrary window trajectory (e.g. from a silence or mismatched run) with a, b fixed."""
    top1_w = np.asarray(top1_w)
    n = len(top1_w); cnt_b = int((top1_w == b).sum()); run_b = max_run(top1_w == b)
    trig = bool(cnt_b * 2 > n and run_b >= min_run)
    return (b if trig else a), trig, cnt_b, run_b


def support_stats(top1_w, cand, min_run=3):
    """For diagnostics: does candidate `cand` get stable support in the window trajectory?"""
    top1_w = np.asarray(top1_w); n = len(top1_w)
    cnt = int((top1_w == cand).sum()); run = max_run(top1_w == cand)
    return {"any": cnt > 0, "run3": run >= min_run, "strict_majority": cnt * 2 > n, "stable": bool(cnt * 2 > n and run >= min_run),
            "frac": cnt / n, "run": int(run)}
