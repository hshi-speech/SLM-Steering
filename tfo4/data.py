"""TFO-04 data access: aligned rows (no gold), native letter logits of every cached condition, TFO-01 X/S/M, helpers."""
import os, sys, json, re, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TFO3 = os.path.normpath(os.path.join(ROOT, "..", "TFO-03")); TFO1 = os.path.normpath(os.path.join(ROOT, "..", "TFO-01"))
sys.path.insert(0, TFO3)
from tfo3.common import items as _items, rows_for as _rows_for, load_perm_logits as _load_perm, logsoftmax_valid, masked_argmax  # noqa
from tfo3.stats import cluster_bootstrap_diff, cluster_signflip_p, holm, mcnemar_exact, cluster_bootstrap_mean  # noqa
CFG = json.load(open(os.path.join(ROOT, "config.json")))
LETTERS = "ABCDEFGH"
POOL = CFG["paths"]["normal_pool"]
ALL_CONDS = ["B", "F", "FQ", "RQ", "FN", "L", "RR", "LN", "B_S", "FQ_S", "RQ_S", "LS", "LM", "XNSQO", "B_dup"]
COUNT_RE = re.compile(r"how many|number of|count|how often|how many times", re.I)


def rows_nogold():
    """Row table without any label: item, r, perm, K, audio_hash, task, sub, is_count."""
    it = _items(); out = []
    for rw in _rows_for():
        m = it[rw["item"]]
        out.append({"row": rw["row"], "item": rw["item"], "r": rw["r"], "perm": rw["perm"], "K": rw["K"], "audio_hash": m["audio_hash"], "task": m["task"], "sub": m["sub"],
                    "is_count": bool(m["sub"] == "Counting" or COUNT_RE.search(m["question"]))})
    return out


def content_of(row, pos): return row["perm"][pos]
def pos_of(row, content): return row["perm"].index(content)


class Logits:
    """Per model: Z[cond] (R, 8) float64 native letter logits; LS[cond] log-softmax over the K valid letters (-inf beyond K)."""
    def __init__(self, tag):
        self.tag = tag; self.rows = rows_nogold(); self.R = len(self.rows); self.K = np.array([r["K"] for r in self.rows]); self.item = np.array([r["item"] for r in self.rows]); self.r = np.array([r["r"] for r in self.rows])
        self.Z = {}; self.meta = {}
        for c in ALL_CONDS:
            p = os.path.join(TFO3, "cache", f"cond_{tag}_{c}.npz")
            if not os.path.exists(p): continue
            z = np.load(p); assert z["LOG"].shape[0] == self.R and (z["rows_item"] == self.item).all() and (z["rows_r"] == self.r).all(), c
            self.Z[c] = z["LOG"].astype(np.float64); self.meta[c] = {"file": os.path.relpath(p, ROOT), "shape": list(z["LOG"].shape), "dtype_stored": str(z["LOG"].dtype), "top1": z["TOP1"], "ntok": z["NTOK"], "sec": z["SEC"]}
        P = _load_perm(tag); assert [(a["item"], a["r"]) for a in P["rows"]] == [(b["item"], b["r"]) for b in self.rows]
        for c, name in [("audio", "X"), ("silence", "S"), ("mismatch", "M")]: self.Z[name] = P["LOG"][c].astype(np.float64)
        self.letter_ids = P["letter_ids"]
        self.LS = {c: self.logsoftmax(self.Z[c]) for c in self.Z}
        self.A = {c: self.argmax(self.Z[c]) for c in self.Z}
        self.prior = self.silence_prior()

    def logsoftmax(self, Z):
        out = np.full_like(Z, -np.inf)
        for i in range(self.R): out[i, :self.K[i]] = logsoftmax_valid(Z[i], self.K[i])
        return out

    def argmax(self, Z): return np.array([masked_argmax(Z[i], self.K[i]) for i in range(self.R)])

    def silence_prior(self):
        pr = np.exp(np.where(np.isfinite(self.LS["S"]), self.LS["S"], -np.inf)); valid = np.arange(8)[None] < self.K[:, None]
        p = (pr * valid).sum(0) / np.maximum(valid.sum(0), 1); return np.where(valid.sum(0) > 0, p, 1.0)

    def debiased(self, c):
        """log-softmax minus log prior (renormalised over the row's K letters); -inf beyond K."""
        out = np.full((self.R, 8), -np.inf)
        for i in range(self.R):
            k = self.K[i]; pri = self.prior[:k] / self.prior[:k].sum(); out[i, :k] = self.LS[c][i, :k] - np.log(pri)
        return out

    def content_scores(self, c, rotations=None):
        """Item-level content scores: sum over (selected) rotations of log-softmax at the content's position. rotations: None = all K; or dict item -> list of r."""
        it = _items(); S = {}
        for i, rw in enumerate(self.rows):
            if rotations is not None and rw["r"] not in rotations.get(rw["item"], []): continue
            d = S.setdefault(rw["item"], np.zeros(8))
            for pos in range(rw["K"]): d[rw["perm"][pos]] += self.LS[c][i, pos]
        return S

    def perm_agg_pred(self, c):
        """Row-level prediction (position) from the all-K content aggregation of condition c."""
        S = self.content_scores(c); it = _items()
        return np.array([pos_of(rw, int(np.argmax(S[rw["item"]][:rw["K"]]))) for rw in self.rows])

    def perm3_pred(self, c):
        """Row-level prediction from the content aggregation over 3 consecutive cyclic rotations starting at the row's own (K<3: all)."""
        byitem = {}
        for i, rw in enumerate(self.rows): byitem.setdefault(rw["item"], {})[rw["r"]] = i
        pred = np.zeros(self.R, int); flagged = np.zeros(self.R, bool)
        for i, rw in enumerate(self.rows):
            K = rw["K"]; rs = [(rw["r"] + k) % K for k in range(min(3, K))]; flagged[i] = K < 3
            d = np.zeros(8)
            for r_ in rs:
                j = byitem[rw["item"]][r_]; rj = self.rows[j]
                for pos in range(K): d[rj["perm"][pos]] += self.LS[c][j, pos]
            pred[i] = pos_of(rw, int(np.argmax(d[:K])))
        return pred, flagged


def gold_positions():
    """Gold position per row. Only analysis / scoring modules import this; predict.py must not."""
    it = _items(); return np.array([rw["perm"].index(it[rw["item"]]["gold_orig"]) for rw in _rows_for()])


def items_meta(): return _items()


def per_item_mean(vals, item_ids, n_items=1000):
    vals = np.asarray(vals, float); s = np.bincount(item_ids, weights=vals, minlength=n_items); c = np.bincount(item_ids, minlength=n_items)
    out = np.full(n_items, np.nan); m = c > 0; out[m] = s[m] / c[m]; return out


def item_weights(mask, item_ids, n_items=1000):
    """Weights that give each item total weight 1 over its rows inside mask."""
    w = np.zeros(len(item_ids)); cnt = np.bincount(item_ids[mask], minlength=n_items); w[mask] = 1.0 / cnt[item_ids[mask]]; return w
