"""Shared linear-probe utilities (GPU, dual-form ridge, nested CV)."""
import numpy as np, torch
from sklearn.model_selection import StratifiedKFold

LAMS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]  # relative to mean(diag K)

def folds_for(strata, n_splits=5, seed=0):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in skf.split(np.zeros(len(strata)), strata)]

class DualRidge:
    """Fit on X (n,d) -> Y (n,k); all λ at once via eigendecomposition of the centred linear kernel."""
    def __init__(self, X, Y):
        self.mu = X.mean(0, keepdim=True); Xc = X - self.mu
        self.scale = Xc.pow(2).mean().sqrt().clamp_min(1e-6); Xc = Xc / self.scale
        self.Xc = Xc; self.ymu = Y.mean(0, keepdim=True)
        K = Xc @ Xc.T; self.kscale = K.diagonal().mean()
        S, U = torch.linalg.eigh(K); self.S, self.U = S.clamp_min(0), U
        self.UtY = U.T @ (Y - self.ymu)
    def predict(self, Xt, lam_rel):
        Xtc = (Xt - self.mu) / self.scale
        alpha = self.U @ (self.UtY / (self.S + lam_rel * self.kscale)[:, None])
        return Xtc @ (self.Xc.T @ alpha) + self.ymu

def masked_argmax(P, n_choices):
    m = torch.arange(P.shape[1], device=P.device)[None] < n_choices[:, None]
    return P.masked_fill(~m, -1e9).argmax(1)

def cv_predict(X, Y, folds, score_fn, lams=LAMS, inner=4, strata=None):
    """Outer-CV predictions with λ chosen by inner CV on each training fold. score_fn(P, idx)->float accuracy.
    Returns (pred_matrix (n,k) stacked over outer folds, chosen lams)."""
    n = X.shape[0]; P = torch.zeros(n, Y.shape[1], device=X.device); chosen = []
    for tr, te in folds:
        tr_t = torch.as_tensor(tr, device=X.device); te_t = torch.as_tensor(te, device=X.device)
        best = (-1, None)
        if len(lams) > 1:
            inner_folds = folds_for(strata[tr] if strata is not None else np.zeros(len(tr), dtype=int), inner, seed=1)
            scores = np.zeros(len(lams))
            for itr, ite in inner_folds:
                a = tr_t[itr]; b = tr_t[ite]
                m = DualRidge(X[a], Y[a])
                for li, lam in enumerate(lams): scores[li] += score_fn(m.predict(X[b], lam), b)
            best = (scores.max(), lams[int(scores.argmax())])
        lam = best[1] if best[1] is not None else lams[0]
        m = DualRidge(X[tr_t], Y[tr_t]); P[te_t] = m.predict(X[te_t], lam); chosen.append(lam)
    return P, chosen

def inner_score_table(X_by_key, Y, folds, score_fn, lams=LAMS, inner=4, strata=None):
    """For nested selection over keys (e.g. layers): inner-CV score for every (key, λ) within each outer fold.
    Returns dict outer_fold_idx -> np.array(len(keys), len(lams))."""
    out = {}
    keys = list(X_by_key)
    for fi, (tr, te) in enumerate(folds):
        tr_t = torch.as_tensor(tr, device=Y.device)
        inner_folds = folds_for(strata[tr] if strata is not None else np.zeros(len(tr), dtype=int), inner, seed=1)
        tab = np.zeros((len(keys), len(lams)))
        for ki, k in enumerate(keys):
            X = X_by_key[k]
            for itr, ite in inner_folds:
                a = tr_t[itr]; b = tr_t[ite]; m = DualRidge(X[a], Y[a])
                for li, lam in enumerate(lams): tab[ki, li] += score_fn(m.predict(X[b], lam), b)
        out[fi] = tab / len(inner_folds)
    return out

def nested_predict(X_by_key, Y, folds, score_fn, lams=LAMS, inner=4, strata=None):
    """Choose (key, λ) by inner CV per outer fold, refit, predict held-out. Returns P, list of chosen (key, λ)."""
    keys = list(X_by_key); tabs = inner_score_table(X_by_key, Y, folds, score_fn, lams, inner, strata)
    n = Y.shape[0]; P = torch.zeros(n, Y.shape[1], device=Y.device); chosen = []
    for fi, (tr, te) in enumerate(folds):
        ki, li = np.unravel_index(tabs[fi].argmax(), tabs[fi].shape); k = keys[ki]; lam = lams[li]
        tr_t = torch.as_tensor(tr, device=Y.device); te_t = torch.as_tensor(te, device=Y.device)
        m = DualRidge(X_by_key[k][tr_t], Y[tr_t]); P[te_t] = m.predict(X_by_key[k][te_t], lam); chosen.append((k, lam))
    return P, chosen, tabs
