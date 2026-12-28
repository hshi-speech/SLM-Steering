"""Same-domain mismatched-audio pairing: same task domain, different audio clip (md5), duration-matched, fixed seed."""
import numpy as np


def build_pairing(meta, seed=0, topk=10):
    rng = np.random.default_rng(seed)
    task = np.array([m["task"] for m in meta]); h = np.array([m["audio_hash"] for m in meta])
    ld = np.log(np.array([m["dur"] for m in meta], dtype=np.float64) + 1e-3)
    rows = []
    for i, m in enumerate(meta):
        cand = np.flatnonzero((task == task[i]) & (h != h[i]))
        d = np.abs(ld[cand] - ld[i]); order = np.argsort(d, kind="stable")[:topk]
        j = int(cand[rng.choice(order)])
        rows.append({"item": i, "donor": j, "task": task[i], "dur": float(meta[i]["dur"]), "donor_dur": float(meta[j]["dur"]),
                     "dataset": meta[i]["dataset"], "donor_dataset": meta[j]["dataset"], "audio_hash": meta[i]["audio_hash"], "donor_hash": meta[j]["audio_hash"]})
    return rows
