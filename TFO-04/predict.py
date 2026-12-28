"""TFO-04 label-free predictions (no answer key is imported or read here). results/pred_<tag>.jsonl, results/pred_meta_<tag>.json"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo4.data import Logits, CFG, POOL, LETTERS, ROOT
from tfo4.signals import pair_quantities
from tfo4.rules import rule_main, avg_logprob, contrast, pool_vote, equal_flip, argmax_valid
assert "g" + "old" not in open(__file__).read().replace("g\" + \"old", ""), "predict.py must not mention the answer key"


def predictions(D):
    q = pair_quantities(D, "L"); a, b = q["a"], q["b"]; K = D.K
    P = {"B": a, "L": b, "RR": D.A["RR"], "FQ": D.A["FQ"]}
    P["main"], trig = rule_main(a, b, q["rank_b_B"], q["dS"], q["d_L"], q["G"])
    P["abl_no_dS"], _ = rule_main(a, b, q["rank_b_B"], q["dS"], q["d_L"], q["G"], use_dS=False)
    P["abl_no_rank"], _ = rule_main(a, b, q["rank_b_B"], q["dS"], q["d_L"], q["G"], use_rank=False)
    P["abl_dS_only"], _ = rule_main(a, b, q["rank_b_B"], q["dS"], q["d_L"], q["G"], use_rank=False, use_avg=False)
    P["abl_plus_2seg"], _ = rule_main(a, b, q["rank_b_B"], q["dS"], q["d_L"], q["G"], extra=(np.nan_to_num(q["d2S"], nan=-1) > 0) & (np.nan_to_num(q["d2M"], nan=-1) > 0))
    P["abl_avg_only"], _ = rule_main(a, b, q["rank_b_B"], q["dS"], q["d_L"], q["G"], use_rank=False, use_dS=False)
    P["avg_BL"] = avg_logprob([D.LS["B"], D.LS["L"]], K)
    P["cd_B"] = contrast(D.LS["B"], D.LS["B_S"], K)
    P["cd_L"] = contrast(D.LS["L"], D.LS["LS"], K)
    pool = [c for c in POOL if c in D.A]
    P["pool_vote"] = pool_vote([D.A[c] for c in pool], [D.LS[c] for c in pool], K); P["pool_mean"] = avg_logprob([D.LS[c] for c in pool], K)
    P["debias_B"] = argmax_valid(D.debiased("B"), K)
    P["perm_agg_B"] = D.perm_agg_pred("B"); P["perm3_B"], perm3_flag = D.perm3_pred("B")
    n_flip = int(trig.sum()); dis = a != b
    P["eq_lowG"] = equal_flip(a, b, dis, -q["G"], n_flip); P["eq_strong_dL"] = equal_flip(a, b, dis, q["d_L"], n_flip)
    P["eq_random"] = equal_flip(a, b, dis, None, n_flip, rng=np.random.default_rng(CFG["seeds"]["eq_random"]))
    aux = {k: q[k] for k in ["disagree", "rank_b_B", "G", "d_L", "dS", "d2S", "d2M", "avg_pref"]}; aux["trigger_main"] = trig; aux["perm3_K_below_3"] = perm3_flag
    return P, aux, n_flip


def main(tag):
    D = Logits(tag); P, aux, n_flip = predictions(D)
    with open(os.path.join(ROOT, "results", f"pred_{tag}.jsonl"), "w") as f:
        for i, rw in enumerate(D.rows):
            rec = {"row": i, "item": rw["item"], "r": rw["r"], "perm": rw["perm"], "K": rw["K"], "audio_hash": rw["audio_hash"], "task": rw["task"], "is_count": rw["is_count"],
                   "pred": {m: LETTERS[int(v[i])] for m, v in P.items()},
                   "aux": {k: (bool(v[i]) if v.dtype == bool else (None if (isinstance(v[i], float) and np.isnan(v[i])) else (float(v[i]) if v.dtype.kind == "f" else int(v[i])))) for k, v in aux.items()}}
            f.write(json.dumps(rec) + "\n")
    man = json.load(open(os.path.join(ROOT, "..", "TFO-03", "results", "manifest.json")))
    def sec(c): return man.get(f"{tag}/{c}", {}).get("mean_forward_sec")
    def tok(c): return man.get(f"{tag}/{c}", {}).get("mean_tokens")
    cost = {"B": {"forwards": 1, "audio_segments": 1, "conds": ["B"]}, "L": {"forwards": 1, "audio_segments": 2, "conds": ["L"]}, "RR": {"forwards": 1, "audio_segments": 2, "conds": ["RR"]}, "FQ": {"forwards": 1, "audio_segments": 1, "conds": ["FQ"]},
            "main": {"forwards": 3, "audio_segments": 4, "conds": ["B", "L", "B_S"]}, "abl_no_dS": {"forwards": 2, "audio_segments": 3, "conds": ["B", "L"]}, "abl_no_rank": {"forwards": 3, "audio_segments": 4, "conds": ["B", "L", "B_S"]},
            "abl_dS_only": {"forwards": 3, "audio_segments": 4, "conds": ["B", "L", "B_S"]}, "abl_plus_2seg": {"forwards": 5, "audio_segments": 8, "conds": ["B", "L", "B_S", "LS", "LM"]}, "abl_avg_only": {"forwards": 2, "audio_segments": 3, "conds": ["B", "L"]},
            "avg_BL": {"forwards": 2, "audio_segments": 3, "conds": ["B", "L"]}, "cd_B": {"forwards": 2, "audio_segments": 2, "conds": ["B", "B_S"]}, "cd_L": {"forwards": 2, "audio_segments": 4, "conds": ["L", "LS"]},
            "pool_vote": {"forwards": 8, "audio_segments": 11, "conds": POOL}, "pool_mean": {"forwards": 8, "audio_segments": 11, "conds": POOL}, "debias_B": {"forwards": 1, "audio_segments": 1, "conds": ["B"], "note": "+ one-off prior"},
            "perm_agg_B": {"forwards": "K (4 for 948 items)", "audio_segments": "K", "conds": ["B x K rotations"]}, "perm3_B": {"forwards": 3, "audio_segments": 3, "conds": ["B x 3 rotations"]},
            "eq_lowG": {"forwards": 2, "audio_segments": 3, "conds": ["B", "L"]}, "eq_strong_dL": {"forwards": 2, "audio_segments": 3, "conds": ["B", "L"]}, "eq_random": {"forwards": 2, "audio_segments": 3, "conds": ["B", "L"]}}
    for m, c in cost.items():
        cs = [x for x in c["conds"] if isinstance(x, str) and sec(x) is not None]
        c["est_latency_ms_from_TFO03"] = (1000 * sum(sec(x) for x in cs)) if cs else None; c["decoder_tokens"] = (sum(tok(x) for x in cs)) if cs else None
    cost["perm_agg_B"]["est_latency_ms_from_TFO03"] = 1000 * 4 * sec("B") if sec("B") else None; cost["perm_agg_B"]["decoder_tokens"] = 4 * tok("B") if tok("B") else None
    cost["perm3_B"]["est_latency_ms_from_TFO03"] = 1000 * 3 * sec("B") if sec("B") else None; cost["perm3_B"]["decoder_tokens"] = 3 * tok("B") if tok("B") else None
    json.dump({"tag": tag, "methods": list(P), "n_flip_main": n_flip, "n_disagree_BL": int(aux["disagree"].sum()), "cost": cost, "note": "offline scoring cost is not deployment cost; latencies are TFO-03 per-row forward means"},
              open(os.path.join(ROOT, "results", f"pred_meta_{tag}.json"), "w"), indent=1)
    print(tag, "rows", D.R, "disagree B/L", int(aux["disagree"].sum()), "main flips", n_flip, "methods", len(P))


if __name__ == "__main__":
    for tag in (sys.argv[1:] or CFG["models"]): main(tag)
