"""Independent scoring of results/pred_<tag>.jsonl against the answer key. results/score_<tag>.json; results/holm.json when all models are scored."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo4.data import Logits, gold_positions, items_meta, per_item_mean, CFG, LETTERS, ROOT, cluster_bootstrap_diff, cluster_signflip_p, holm, mcnemar_exact
from tfo4.rules import equal_flip
NB, NP = 10000, 10000
MAIN = CFG["main_comparisons_per_model"]
EXTRA = ["main-L", "main-RR", "main-cd_B", "main-pool_vote", "main-pool_mean", "main-debias_B", "main-perm_agg_B", "main-eq_lowG", "main-eq_strong_dL", "main-abl_no_rank", "main-abl_dS_only", "main-abl_avg_only",
         "abl_no_dS-B", "abl_no_rank-B", "abl_dS_only-B", "abl_plus_2seg-B", "abl_avg_only-B", "avg_BL-B", "cd_B-B", "cd_L-B", "pool_vote-B", "pool_mean-B", "debias_B-B", "perm_agg_B-B", "perm3_B-B", "L-B", "RR-B", "FQ-B", "eq_lowG-B", "eq_strong_dL-B", "eq_random-B"]


def main(tag):
    D = Logits(tag); g = gold_positions(); it = items_meta(); R = D.R; N = 1000
    P = [json.loads(l) for l in open(os.path.join(ROOT, "results", f"pred_{tag}.jsonl"))]; assert len(P) == R
    meta = json.load(open(os.path.join(ROOT, "results", f"pred_meta_{tag}.json")))
    methods = list(P[0]["pred"]); pred = {m: np.array([LETTERS.index(p["pred"][m]) for p in P]) for m in methods}
    assert (pred["B"] == D.A["B"]).all() and (pred["L"] == D.A["L"]).all()
    task_i = np.array([m["task"] for m in it]); clus_i = np.array([m["audio_hash"] for m in it]); K_i = np.array([m["K"] for m in it]); cnt_i = np.zeros(N, bool)
    for p in P: cnt_i[p["item"]] = p["is_count"]
    item = D.item; rot = D.r; ok = {m: (pred[m] == g).astype(float) for m in methods}; pi = {m: per_item_mean(ok[m], item) for m in methods}
    okB = ok["B"]; or_rows = np.maximum(okB, ok["L"]); pi_or = per_item_mean(or_rows, item); accB = pi["B"].mean(); acc_or = pi_or.mean()
    out = {"tag": tag, "rows": R, "items": N, "n_disagree_BL": meta["n_disagree_BL"], "n_flip_main": meta["n_flip_main"], "oracle_BL_acc_item": acc_or * 100, "methods": {}, "comparisons": {}}
    for m in methods:
        chg = pred[m] != pred["B"]; fix = int((chg & (ok[m] == 1)).sum()); brk = int((chg & (okB == 1)).sum()); ww = int((chg & (ok[m] == 0) & (okB == 0)).sum())
        d = {"acc_item": pi[m].mean() * 100, "acc_r0": ok[m][rot == 0].mean() * 100, "acc_rows": ok[m].mean() * 100, "trigger_rows": int(chg.sum()), "trigger_rate": chg.mean() * 100, "wrong_to_right": fix, "right_to_wrong": brk, "wrong_to_wrong": ww, "net": fix - brk,
             "damage_rate": brk / max(int(okB.sum()), 1) * 100, "retained_oracle_fraction": ((pi[m].mean() - accB) / (acc_or - accB)) if acc_or - accB > 1e-12 else None,
             "by_task": {t: pi[m][task_i == t].mean() * 100 for t in ["sound", "music", "speech"]}, "by_count": {"count": pi[m][cnt_i].mean() * 100, "non_count": pi[m][~cnt_i].mean() * 100}, "by_K": {int(k): pi[m][K_i == k].mean() * 100 for k in [2, 4, 5, 8]},
             "cost": meta["cost"].get(m)}
        out["methods"][m] = d
    # perm3: rows with K<3 singled out
    f3 = np.array([p["aux"]["perm3_K_below_3"] for p in P]); out["methods"]["perm3_B"]["rows_K_below_3"] = int(f3.sum()); out["methods"]["perm3_B"]["acc_rows_K_ge_3"] = ok["perm3_B"][~f3].mean() * 100; out["methods"]["B"]["acc_rows_K_ge_3"] = okB[~f3].mean() * 100
    # equal random flips, 100 repetitions (label-free procedure re-run here)
    dis = np.array([p["aux"]["disagree"] for p in P]); n_flip = meta["n_flip_main"]; accs = []; nets = []
    for s in range(100):
        pr = equal_flip(pred["B"], pred["L"], dis, None, n_flip, rng=np.random.default_rng(1000 + s)); o = (pr == g).astype(float); accs.append(per_item_mean(o, item).mean() * 100)
        chg = pr != pred["B"]; nets.append(int((chg & (o == 1)).sum()) - int((chg & (okB == 1)).sum()))
    out["eq_random_100"] = {"acc_mean": float(np.mean(accs)), "acc_sd": float(np.std(accs)), "net_mean": float(np.mean(nets)), "net_sd": float(np.std(nets)), "frac_reps_at_or_above_main": float(np.mean(np.array(accs) >= out["methods"]["main"]["acc_item"]))}
    for name in MAIN + EXTRA:
        y, x = name.split("-")
        if y not in pi or x not in pi: continue
        dlt, lo, hi = cluster_bootstrap_diff(pi[x], pi[y], clus_i, n_boot=NB, seed=CFG["seeds"]["bootstrap"]); p, _ = cluster_signflip_p(pi[x], pi[y], clus_i, n_perm=NP, seed=CFG["seeds"]["randomisation"])
        chg = pred[y] != pred[x]; r0 = rot == 0
        out["comparisons"][name] = {"delta_pp": dlt * 100, "ci95": [lo * 100, hi * 100], "p_signflip": p, "main_family": name in MAIN, "changed_rows": int(chg.sum()), "y_only_right": int((chg & (ok[y] == 1) & (ok[x] == 0)).sum()), "x_only_right": int((chg & (ok[x] == 1) & (ok[y] == 0)).sum()),
                                    "delta_r0_pp": (ok[y][r0].mean() - ok[x][r0].mean()) * 100, "mcnemar_r0_p": mcnemar_exact(int(((ok[x] == 1) & (ok[y] == 0) & r0).sum()), int(((ok[x] == 0) & (ok[y] == 1) & r0).sum()))}
    # main-rule trigger analysis with labels (post hoc): u of the accepted rows
    trig = np.array([p["aux"]["trigger_main"] for p in P]); u = (ok["L"] - okB)[trig]
    out["main_trigger"] = {"n": int(trig.sum()), "fix": int((u == 1).sum()), "break": int((u == -1).sum()), "ww": int((u == 0).sum()), "precision": float((u == 1).mean()) if trig.any() else None}
    json.dump(out, open(os.path.join(ROOT, "results", f"score_{tag}.json"), "w"), indent=1)
    mm = out["methods"]; print(f"{tag}: B {mm['B']['acc_item']:.2f} | L {mm['L']['acc_item']:.2f} | oracle B∪L {acc_or*100:.2f} | main {mm['main']['acc_item']:.2f} (flip {mm['main']['trigger_rows']}, +{mm['main']['wrong_to_right']} −{mm['main']['right_to_wrong']} ww {mm['main']['wrong_to_wrong']}) | no_dS {mm['abl_no_dS']['acc_item']:.2f} | avg_BL {mm['avg_BL']['acc_item']:.2f} | perm3 {mm['perm3_B']['acc_item']:.2f} | cd_B {mm['cd_B']['acc_item']:.2f} | pool_vote {mm['pool_vote']['acc_item']:.2f} | perm_agg {mm['perm_agg_B']['acc_item']:.2f}")
    print("   " + " | ".join(f"{n} {v['delta_pp']:+.2f} [{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}] p={v['p_signflip']:.3g}" for n, v in out["comparisons"].items() if v["main_family"]) + f" | eq_random {out['eq_random_100']['acc_mean']:.2f}±{out['eq_random_100']['acc_sd']:.2f}")


def holm_all():
    ps = []; keys = []
    for tag in CFG["models"]:
        p = os.path.join(ROOT, "results", f"score_{tag}.json")
        if not os.path.exists(p): return
        s = json.load(open(p))
        for n in MAIN: keys.append(f"{tag}/{n}"); ps.append(s["comparisons"][n]["p_signflip"])
    adj = holm(ps); out = {k: {"p": p, "p_holm": a} for k, p, a in zip(keys, ps, adj)}
    json.dump(out, open(os.path.join(ROOT, "results", "holm.json"), "w"), indent=1); print("holm:", {k: round(v["p_holm"], 4) for k, v in out.items()})


if __name__ == "__main__":
    for tag in (sys.argv[1:] or CFG["models"]): main(tag)
    holm_all()
