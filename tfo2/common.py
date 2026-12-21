import json, os, hashlib
import numpy as np, torch
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "config.json")))
TFO1 = os.path.join(ROOT, "..", "TFO-01")
LETTERS = "ABCDEFGH"


def items():
    return json.load(open(os.path.join(TFO1, "results", "items.json")))


def pairing(tag):
    return json.load(open(os.path.join(TFO1, "results", f"pairing_{tag}.json")))


def table():
    return pq.read_table(CFG["data"]["parquet"])


def build_text(question, choices):
    import sys; sys.path.insert(0, "/home/zixiongsu/steering")
    import cache_multi as cm
    cm.PROMPT_STYLE = CFG["data"]["prompt"]
    return cm.build_text(question, choices)


def load_audio(b):
    import sys; sys.path.insert(0, "/home/zixiongsu/steering")
    import cache_multi as cm
    return cm.load_audio(b)


def masked_argmax(x, K):
    x = np.asarray(x, dtype=np.float64).copy(); x[K:] = -1e9; return int(x.argmax())


def load_perm_logits(tag):
    """Native letter logits for every row and condition of the TFO-01 formal cache (mmap; H is not read)."""
    d = torch.load(os.path.join(TFO1, "cache", f"perm_{tag}.pt"), map_location="cpu", weights_only=False, mmap=True)
    return {"rows": d["rows"], "conds": list(d["conds"]), "LOG": {c: d["LOG"][c].float().numpy() for c in d["conds"]},
            "meta": d["meta"], "pairing": d["pairing"]}


def cell_of(s_ok, a_ok, same):
    if s_ok and a_ok: return "text_kept"
    if s_ok and not a_ok: return "audio_broke"
    if (not s_ok) and a_ok: return "audio_fixed"
    if same: return "ignored"
    return "misheard"

CELLS = ["text_kept", "audio_broke", "audio_fixed", "ignored", "misheard"]
