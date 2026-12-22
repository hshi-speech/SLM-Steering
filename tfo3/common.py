"""Shared helpers for TFO-03 (paths, items, TFO-01 caches, aggregation)."""
import json, os, sys, hashlib, re
import numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "config.json")))
TFO1 = os.path.normpath(os.path.join(ROOT, "..", "TFO-01"))
TFO2 = os.path.normpath(os.path.join(ROOT, "..", "TFO-02"))
sys.path.insert(0, os.path.normpath(os.path.join(ROOT, "..")))
LETTERS = "ABCDEFGH"
TAGS = CFG["models_run_order"]
CONDS = list(CFG["conditions"])
_prefix = re.compile(r"^\(([A-Ha-h])\)\s*")

_ITEMS = None
def items():
    global _ITEMS
    if _ITEMS is None: _ITEMS = json.load(open(os.path.join(TFO1, "results", "items.json")))
    return _ITEMS

def pairing(tag):
    return json.load(open(os.path.join(TFO1, "results", f"pairing_{tag}.json")))

def table():
    import pyarrow.parquet as pq
    return pq.read_table(CFG["data"]["parquet"])

def load_audio(b):
    import cache_multi as cm
    return cm.load_audio(b)

def rows_for(tag=None):
    """Row list identical to TFO-01: for each item, all K cyclic rotations. perm[j] = original option shown at position j."""
    it = items(); rows = []
    for m in it:
        K = m["K"]
        for r in range(K):
            perm = [(j + r) % K for j in range(K)]
            rows.append({"row": len(rows), "item": m["item"], "r": r, "perm": perm, "gold_pos": perm.index(m["gold_orig"]), "K": K})
    return rows

def clean_choices(choices):
    return [_prefix.sub("", c).strip() for c in choices]

def build_QO(question, shown_choices):
    """Q = question only; O = option block + answer instruction. Q + '\\n' + O == cache_multi.build_text(question, shown) (P0)."""
    clean = clean_choices(shown_choices)
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(clean))
    O = f"Please choose the answer from the following options:\n{opts}\nAnswer with the option's letter from the given choices directly."
    return question, O

def load_perm_logits(tag):
    """TFO-01 formal cache: rows + native letter logits (R, 8) per condition + native top-1 token ids + token counts."""
    d = torch.load(os.path.join(TFO1, "cache", f"perm_{tag}.pt"), map_location="cpu", weights_only=False, mmap=True)
    return {"rows": d["rows"], "conds": list(d["conds"]), "LOG": {c: d["LOG"][c].float().numpy() for c in d["conds"]},
            "TOP1": {c: d["TOP1"][c].numpy() for c in d["conds"]}, "NTOK": {c: d["NTOK"][c].numpy() for c in d["conds"]},
            "letter_ids": list(d["head"]["letter_ids"]), "meta": d["meta"], "pairing": d["pairing"]}

def masked_argmax(z, K):
    z = np.asarray(z, dtype=np.float64).copy(); z[K:] = -1e9; return int(z.argmax())

def logsoftmax_valid(z, K):
    z = np.asarray(z[:K], dtype=np.float64); z = z - z.max(); return z - np.log(np.exp(z).sum())

def preds_from_logits(LOG, Ks):
    return np.array([masked_argmax(LOG[i], Ks[i]) for i in range(len(Ks))])

def per_item_mean(vals, item_ids, n_items=None):
    """Mean of vals over each item's rows (rows ordered arbitrarily). Returns array indexed by item id 0..n-1."""
    item_ids = np.asarray(item_ids); vals = np.asarray(vals, float)
    n = n_items or (item_ids.max() + 1)
    s = np.bincount(item_ids, weights=vals, minlength=n); c = np.bincount(item_ids, minlength=n)
    out = np.full(n, np.nan); m = c > 0; out[m] = s[m] / c[m]; return out

def content_soft_pred(LOG, rows):
    """Cross-rotation aggregation: sum over rotations of log-softmax by option content; argmax content per item (K forwards)."""
    it = items(); acc = {}
    for i, rw in enumerate(rows):
        ls = logsoftmax_valid(LOG[i], rw["K"]); d = acc.setdefault(rw["item"], np.zeros(8))
        for pos in range(rw["K"]): d[rw["perm"][pos]] += ls[pos]
    pred = {}
    for i_, d in acc.items(): pred[i_] = int(np.argmax(d[:it[i_]["K"]]))
    return pred  # item -> original content index

def cluster_ids(rows):
    it = items(); return np.array([it[r["item"]]["audio_hash"] for r in rows])

def code_version():
    import subprocess
    try: return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception: return "uncommitted"

def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()
