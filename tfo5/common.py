"""TFO-05 shared helpers (reuses TFO-03 adapters / rows / audio loading)."""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TFO3 = os.path.normpath(os.path.join(ROOT, "..", "TFO-03")); TFO1 = os.path.normpath(os.path.join(ROOT, "..", "TFO-01")); TFO4 = os.path.normpath(os.path.join(ROOT, "..", "TFO-04"))
sys.path.insert(0, TFO3)
from tfo3.common import items, pairing, table, load_audio, rows_for, masked_argmax, logsoftmax_valid, build_QO, LETTERS  # noqa
from tfo3.stats import cluster_bootstrap_diff, cluster_signflip_p, holm, mcnemar_exact, cluster_bootstrap_mean  # noqa
from tfo3.models import load as load_model, SR  # noqa
CFG = json.load(open(os.path.join(ROOT, "config.json")))
TAGS = CFG["models_run_order"]
TOK_PER_SEC = {"qwenomni": 25.0, "qwen2audio": 25.0, "voxtral": 12.5}


def window_layers(L):
    """TFO-01 window: 1-indexed ceil(0.5L)..floor(0.9L) -> 0-indexed list."""
    lo = int(np.ceil(0.5 * L)); hi = int(np.floor(0.9 * L)); return list(range(lo - 1, hi))


def mata_layers(L, literal=False):
    if literal: return list(range(10, 21))
    return list(range(int(round(0.357 * L)), int(round(0.714 * L)) + 1))


def valid_audio_tokens(family, dur):
    return int(np.ceil(dur * TOK_PER_SEC[family]))


def baseline_logits(tag, cond="B"):
    z = np.load(os.path.join(TFO3, "cache", f"cond_{tag}_{cond}.npz")); return z["LOG"].astype(np.float64)


def gold_positions():
    it = items(); return np.array([rw["perm"].index(it[rw["item"]]["gold_orig"]) for rw in rows_for()])


def per_item_mean(vals, item_ids, n_items=1000):
    vals = np.asarray(vals, float); s = np.bincount(item_ids, weights=vals, minlength=n_items); c = np.bincount(item_ids, minlength=n_items)
    out = np.full(n_items, np.nan); m = c > 0; out[m] = s[m] / c[m]; return out
