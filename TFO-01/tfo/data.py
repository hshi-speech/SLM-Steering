"""Uniform row-level trajectory dataset from either an old single-permutation cache or a TFO-01 formal perm cache."""
import json, os, torch, numpy as np
from .lens import lens_logits

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ITEMS = None
def items():
    global ITEMS
    if ITEMS is None: ITEMS = json.load(open(os.path.join(ROOT, "results/items.json")))
    return ITEMS


def load_rows(path, device="cuda"):
    """Returns dict(tag, L, conds, rows[list of dict], lens{cond: np (R, L, 8) float32 with last layer = native letter logits}).
    Row dict: row, item, r, perm, K, task, sub, dataset, difficulty, audio_hash, (donor)."""
    d = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    it = items()
    if "rows" in d:  # formal perm cache
        rows = []
        for rm in d["rows"]:
            m = it[rm["item"]]
            rows.append({**rm, "task": m["task"], "sub": m["sub"], "dataset": m["dataset"], "difficulty": m["difficulty"], "audio_hash": m["audio_hash"], "id": m["id"]})
        lens = {}
        for c in d["conds"]:
            x = d["LENS"][c].clone().float(); x[:, -1] = d["LOG"][c].float(); lens[c] = x.numpy()
        return {"tag": d["tag"], "model": d["model"], "L": d["LENS"]["audio"].shape[1], "conds": list(d["conds"]), "rows": rows, "lens": lens, "kind": "formal",
                "pairing": d.get("pairing"), "native_top1": {c: d["TOP1"][c].numpy() for c in d["conds"]}, "head": d["head"]}
    # old cache: one permutation per item
    meta = d["meta"]; rows = []
    for m in meta:
        i = m["i"]; K = m["n_choices"]; g0 = it[i]["gold_orig"]
        r = (g0 - m["gold"]) % K if d.get("rotate") else 0
        perm = [(j + r) % K for j in range(K)]; assert perm[m["gold"]] == g0
        rows.append({"row": i, "item": i, "r": r, "perm": perm, "K": K, "task": m["task"], "sub": m["sub"], "dataset": m["dataset"], "difficulty": m["difficulty"],
                     "audio_hash": it[i]["audio_hash"], "id": m["id"]})
    head = d.get("head") or torch.load(os.path.join(ROOT, "..", "cache/head_omni7b.pt"), map_location="cpu", weights_only=False)
    lens = {}
    for c in d["conds"]:
        x = lens_logits(d["H"][c], head, device=device); x[:, -1] = d["LOG"][c].float(); lens[c] = x.numpy()
    return {"tag": os.path.basename(path).replace("mmau_", "").replace(".pt", ""), "model": d.get("model"), "L": d["H"]["audio"].shape[1], "conds": list(d["conds"]),
            "rows": rows, "lens": lens, "kind": "screening", "head": head}


def gold_pos(row):
    return row["perm"].index(items()[row["item"]]["gold_orig"])


def content_of(row, pos):
    return row["perm"][pos]  # original option index shown at display position pos
