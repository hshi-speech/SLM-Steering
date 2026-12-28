"""Write results/pred_<tag>.jsonl (one line per row, letter predictions for every finished condition) from cache/cond_*.npz. Predictions are exported before scoring."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo3.common import CFG, items, rows_for, masked_argmax, CONDS, LETTERS, ROOT

def load_cond(tag, cond):
    p = os.path.join(ROOT, "cache", f"cond_{tag}_{cond}.npz"); return np.load(p) if os.path.exists(p) else None

def main(tag):
    it = items(); rows = rows_for(); C = {c: load_cond(tag, c) for c in CONDS}; C = {c: z for c, z in C.items() if z is not None}
    if not C: print(tag, "no finished conditions"); return
    for c, z in C.items(): assert z["LOG"].shape[0] == len(rows) and (z["rows_item"] == np.array([r["item"] for r in rows])).all(), c
    lid = None
    with open(os.path.join(ROOT, "results", f"pred_{tag}.jsonl"), "w") as f:
        for i, rw in enumerate(rows):
            m = it[rw["item"]]
            rec = {"row": i, "item": rw["item"], "id": m["id"], "r": rw["r"], "perm": rw["perm"], "K": rw["K"], "gold_pos": rw["gold_pos"], "audio_hash": m["audio_hash"], "task": m["task"], "sub": m["sub"],
                   "pred": {c: LETTERS[masked_argmax(z["LOG"][i], rw["K"])] for c, z in C.items()}, "n_tokens": {c: int(z["NTOK"][i, 0]) for c, z in C.items()}}
            f.write(json.dumps(rec) + "\n")
    print(tag, "exported", len(rows), "rows for", sorted(C))

if __name__ == "__main__":
    for tag in (sys.argv[1:] or CFG["models_run_order"]): main(tag)
