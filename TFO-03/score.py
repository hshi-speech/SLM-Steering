"""Score TFO-03 conditions for one model from cache/cond_<tag>_<cond>.npz (+ results/pred_<tag>.jsonl written beforehand).
results/score_<tag>.json: per-condition accuracy under three aggregations, paired comparisons (cluster bootstrap CI, cluster sign-flip p, Holm),
fix/break decomposition, rotation consistency, real-vs-silence, cost, P0-group tracking, count-type check, debias sensitivity, decision flags, cases."""
import sys, os, json, re, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo3.common import CFG, items, rows_for, masked_argmax, logsoftmax_valid, per_item_mean, content_soft_pred, load_perm_logits, CONDS, LETTERS, ROOT, code_version
from tfo3.stats import cluster_bootstrap_diff, cluster_signflip_p, holm, mcnemar_exact

NB = 10000; NP = 10000
COMPS = ["B_dup-B", "L-B_dup", "RR-B_dup", "LN-B_dup", "LS-B_dup", "FQ-B", "FQ-RQ", "FQ-FN", "F-B", "L-FQ", "L-RR", "L-B", "L-RQ", "L-LN", "L-LS", "L-LM", "RQ-B", "FN-B", "RR-B", "LN-B", "LS-B", "LM-B", "XNSQO-B", "L-XNSQO", "LS-XNSQO", "B_S-B", "FQ_S-FQ", "RQ_S-RQ", "FQ_S-B_S", "RQ_S-B_S", "FQ_S-RQ_S"]
HOLM = CFG["main_comparisons"]["holm_family_per_model"]
COUNT_RE = re.compile(r"how many|number of|count|how often|how many times", re.I)

def main(tag):
    it = items(); rows = rows_for(); R = len(rows); N = len(it)
    K = np.array([r["K"] for r in rows]); g = np.array([r["gold_pos"] for r in rows]); item = np.array([r["item"] for r in rows]); rot = np.array([r["r"] for r in rows])
    task_i = np.array([m["task"] for m in it]); clus_i = np.array([m["audio_hash"] for m in it]); sub_i = np.array([m["sub"] for m in it])
    man = json.load(open(os.path.join(ROOT, "results", "manifest.json"))) if os.path.exists(os.path.join(ROOT, "results", "manifest.json")) else {}
    C = {}
    for c in CONDS:
        p = os.path.join(ROOT, "cache", f"cond_{tag}_{c}.npz")
        if os.path.exists(p): C[c] = np.load(p)
    if not C: print(tag, "nothing to score"); return
    # predictions exported before scoring: check consistency
    pj = os.path.join(ROOT, "results", f"pred_{tag}.jsonl"); assert os.path.exists(pj), "run export_preds.py first"
    P = [json.loads(l) for l in open(pj)]; assert len(P) == R
    pred = {c: np.array([masked_argmax(z["LOG"][i], K[i]) for i in range(R)]) for c, z in C.items()}
    for c in C:
        if c in P[0]["pred"]: assert all(LETTERS[pred[c][i]] == P[i]["pred"][c] for i in range(R)), c
    ok = {c: (pred[c] == g).astype(float) for c in C}; pi = {c: per_item_mean(ok[c], item, N) for c in C}
    lid = load_perm_logits(tag)["letter_ids"]
    out = {"tag": tag, "model": CFG["models"][tag]["hf"], "code_version": code_version(), "rows": R, "items": N, "unique_clips": int(len(set(clus_i))), "conditions": {}, "unrun": [c for c in CONDS if c not in C]}
    for c, z in C.items():
        soft = content_soft_pred(z["LOG"], rows); content = np.array([rows[i]["perm"][pred[c][i]] for i in range(R)])
        cons = np.mean([len(set(content[item == i_])) == 1 for i_ in range(N)])
        pos_marg = np.bincount(pred[c][K == 4], minlength=4)[:4] / (K == 4).sum()
        mk = man.get(f"{tag}/{c}", {})
        out["conditions"][c] = {"segments": CFG["conditions"][c]["segments"], "audio_encodes_per_item": sum(s in "XSM" for s in CFG["conditions"][c]["segments"]),
                                "acc_item": float(pi[c].mean() * 100), "acc_r0": float(ok[c][rot == 0].mean() * 100), "acc_content_soft_K": float(np.mean([soft[i_] == it[i_]["gold_orig"] for i_ in range(N)]) * 100), "acc_rows": float(ok[c].mean() * 100),
                                "by_task": {t: float(pi[c][task_i == t].mean() * 100) for t in ["sound", "music", "speech"]}, "rotation_content_consistency": float(cons * 100),
                                "letter_marginal_K4": pos_marg.round(4).tolist(), "first_token_letter_rate": float(np.isin(z["TOP1"], lid).mean() * 100),
                                "mean_tokens": float(z["NTOK"][:, 0].mean()), "mean_audio_tokens": float(z["NTOK"][:, 1].mean()), "mean_forward_sec": float(z["SEC"].mean()), "peak_mem_GB": mk.get("peak_mem_GB"), "wall_min": mk.get("wall_min")}
    # ---- paired comparisons
    comps = {}
    for name in COMPS:
        y, x = name.split("-")
        if y not in C or x not in C: continue
        d, lo, hi = cluster_bootstrap_diff(pi[x], pi[y], clus_i, n_boot=NB, seed=CFG["seeds"]["bootstrap"]); p, _ = cluster_signflip_p(pi[x], pi[y], clus_i, n_perm=NP, seed=CFG["seeds"]["permutation"])
        fx = pred[y] != pred[x]; wr = int((fx & (ok[y] == 1)).sum()); rw = int((fx & (ok[x] == 1)).sum()); ww = int((fx & (ok[y] == 0) & (ok[x] == 0)).sum())
        r0 = rot == 0
        comps[name] = {"delta_pp": d * 100, "ci95": [lo * 100, hi * 100], "p_signflip": p, "changed_rows": int(fx.sum()), "wrong_to_right": wr, "right_to_wrong": rw, "wrong_to_wrong": ww, "net": wr - rw,
                       "delta_r0_pp": float((ok[y][r0].mean() - ok[x][r0].mean()) * 100), "mcnemar_r0_p": mcnemar_exact(int(((ok[x] == 1) & (ok[y] == 0) & r0).sum()), int(((ok[x] == 0) & (ok[y] == 1) & r0).sum())),
                       "delta_soft_pp": out["conditions"][y]["acc_content_soft_K"] - out["conditions"][x]["acc_content_soft_K"],
                       "by_task_delta_pp": {t: float((pi[y][task_i == t].mean() - pi[x][task_i == t].mean()) * 100) for t in ["sound", "music", "speech"]}}
    fam = [n for n in HOLM if n in comps]
    if fam:
        adj = holm([comps[n]["p_signflip"] for n in fam])
        for n, a in zip(fam, adj): comps[n]["p_holm"] = a
    out["comparisons"] = comps
    # ---- real vs silence and difference-in-differences
    rvs = {}
    for base in ["B", "FQ", "RQ"]:
        if base in C and base + "_S" in C:
            d, lo, hi = cluster_bootstrap_diff(pi[base + "_S"], pi[base], clus_i, n_boot=NB); rvs[f"{base} minus {base}_S"] = {"delta_pp": d * 100, "ci95": [lo * 100, hi * 100]}
    if all(k in C for k in ["B", "B_S", "FQ", "FQ_S"]):
        did_x = pi["B"] - pi["B_S"]; did_y = pi["FQ"] - pi["FQ_S"]; d, lo, hi = cluster_bootstrap_diff(did_x, did_y, clus_i, n_boot=NB); rvs["DiD (FQ-FQ_S) - (B-B_S)"] = {"delta_pp": d * 100, "ci95": [lo * 100, hi * 100]}
    if all(k in C for k in ["B", "B_S", "RQ", "RQ_S"]):
        d, lo, hi = cluster_bootstrap_diff(pi["B"] - pi["B_S"], pi["RQ"] - pi["RQ_S"], clus_i, n_boot=NB); rvs["DiD (RQ-RQ_S) - (B-B_S)"] = {"delta_pp": d * 100, "ci95": [lo * 100, hi * 100]}
    if all(k in C for k in ["L", "LS", "XNSQO", "LN"]):
        d, lo, hi = cluster_bootstrap_diff(pi["LN"] - pi["XNSQO"], pi["L"] - pi["LS"], clus_i, n_boot=NB); rvs["interaction (L-LS) - (LN-XNSQO)"] = {"delta_pp": d * 100, "ci95": [lo * 100, hi * 100], "note": "value of the second real segment with vs without the question before it"}
    out["real_vs_silence"] = rvs
    # ---- count-type questions
    cnt_i = np.array([(sub_i[i_] == "Counting") or bool(COUNT_RE.search(it[i_]["question"])) for i_ in range(N)])
    cq = {"n_items": int(cnt_i.sum()), "acc": {c: float(pi[c][cnt_i].mean() * 100) for c in C}, "delta_vs_B": {}}
    for c in ["L", "RR", "LN", "FQ", "RQ"]:
        if c in C and "B" in C:
            d, lo, hi = cluster_bootstrap_diff(pi["B"][cnt_i], pi[c][cnt_i], clus_i[cnt_i], n_boot=NB); cq["delta_vs_B"][c] = {"delta_pp": d * 100, "ci95": [lo * 100, hi * 100]}
    if "B" in C and "L" in C:
        d, lo, hi = cluster_bootstrap_diff(pi["B"][~cnt_i], pi["L"][~cnt_i], clus_i[~cnt_i], n_boot=NB); cq["L_minus_B_non_count"] = {"delta_pp": d * 100, "ci95": [lo * 100, hi * 100]}
    out["count_questions"] = cq
    # ---- P0 fixed groups tracking
    p0p = os.path.join(ROOT, "results", f"p0_rows_{tag}.npz"); trk = {}
    if os.path.exists(p0p):
        z0 = np.load(p0p, allow_pickle=True); grp = z0["group"].astype(str); cell = z0["cell"].astype(str); stable = z0["stable"]
        # agreement of the re-run B with the TFO-01 audio prediction used to define the groups
        if "B" in C: trk["B_agrees_with_TFO01_audio_pred"] = float((pred["B"] == z0["a"]).mean() * 100)
        for gname, m in [("support_up", grp == "support_up"), ("support_flat", grp == "support_flat"), ("support_down", grp == "support_down"), ("ignored_all", cell == "ignored"), ("ignored_stable", stable),
                         ("misheard", cell == "misheard"), ("audio_fixed", cell == "audio_fixed"), ("text_kept", cell == "text_kept"), ("audio_broke", cell == "audio_broke")]:
            if m.sum() == 0: continue
            rec = {"rows": int(m.sum()), "items": int(len(np.unique(item[m]))), "acc": {}}
            for c in C:
                w = np.zeros(R); cnt = np.bincount(item[m], minlength=N); w[m] = 1.0 / cnt[item[m]]
                rec["acc"][c] = float(np.sum(ok[c][m] * w[m]) / np.sum(w[m]) * 100)
            trk[gname] = rec
    out["p0_tracking"] = trk
    # ---- debias sensitivity (fixed label-free silence prior from TFO-01 silence run)
    T1 = load_perm_logits(tag); zS = T1["LOG"]["silence"]; valid = np.arange(8)[None] < K[:, None]; prs = np.zeros((R, 8))
    for i in range(R): prs[i, :K[i]] = np.exp(logsoftmax_valid(zS[i], K[i]))
    prior = (prs * valid).sum(0) / np.maximum(valid.sum(0), 1); prior = np.where(valid.sum(0) > 0, prior, 1.0)
    dpred = {c: np.array([int((logsoftmax_valid(z["LOG"][i], K[i]) - np.log(prior[:K[i]] / prior[:K[i]].sum())).argmax()) for i in range(R)]) for c, z in C.items()}
    dpi = {c: per_item_mean((dpred[c] == g).astype(float), item, N) for c in C}
    deb = {"prior": prior[:4].round(4).tolist(), "acc_item": {c: float(dpi[c].mean() * 100) for c in C}, "delta_vs_native_same_cond": {c: float((dpi[c].mean() - pi[c].mean()) * 100) for c in C}, "comparisons": {}}
    for name in ["FQ-B", "FQ-RQ", "L-FQ", "L-RR", "L-B", "F-B"]:
        y, x = name.split("-")
        if y in C and x in C:
            d, lo, hi = cluster_bootstrap_diff(dpi[x], dpi[y], clus_i, n_boot=NB); deb["comparisons"][name] = {"delta_pp": d * 100, "ci95": [lo * 100, hi * 100]}
    out["debias_sensitivity"] = deb
    # ---- decision flags
    def pos(name): return name in comps and comps[name]["ci95"][0] > 0
    dec = {"FQ_beats_B": pos("FQ-B"), "FQ_beats_RQ": pos("FQ-RQ"), "FQ_real_gain_exceeds_B_real_gain": (rvs.get("DiD (FQ-FQ_S) - (B-B_S)", {}).get("delta_pp", 0) > 0) if "DiD (FQ-FQ_S) - (B-B_S)" in rvs else None,
           "L_beats_B": pos("L-B"), "L_beats_FQ": pos("L-FQ"), "L_beats_RR": pos("L-RR"), "L_beats_LS": pos("L-LS"), "L_beats_LM": pos("L-LM")}
    dec["keep_question_first"] = bool(dec["FQ_beats_B"] and dec["FQ_beats_RQ"] and dec["FQ_real_gain_exceeds_B_real_gain"])
    dec["advance_relisten"] = bool(dec["L_beats_B"] and dec["L_beats_FQ"] and dec["L_beats_RR"] and dec["L_beats_LS"])
    out["decision"] = dec
    # ---- cases (original order): B wrong & L right / B right & L wrong, with P0 group
    cases = {"L_fixes_B": [], "L_breaks_B": [], "FQ_fixes_B": [], "FQ_breaks_B": []}
    if "B" in C:
        g0 = np.load(p0p, allow_pickle=True)["group"].astype(str) if os.path.exists(p0p) else np.array([""] * R)
        for key, y in [("L_fixes_B", "L"), ("L_breaks_B", "L"), ("FQ_fixes_B", "FQ"), ("FQ_breaks_B", "FQ")]:
            if y not in C: continue
            want_fix = key.endswith("fixes_B")
            for i in np.flatnonzero((rot == 0) & ((ok["B"] == 0) & (ok[y] == 1) if want_fix else (ok["B"] == 1) & (ok[y] == 0))):
                if len(cases[key]) >= 6: break
                m = it[item[i]]
                cases[key].append({"item": int(item[i]), "id": m["id"], "task": m["task"], "sub": m["sub"], "dur": m["dur"], "question": m["question"], "choices": [f"{LETTERS[k]}. {ch}" for k, ch in enumerate(m["choices"])], "gold": LETTERS[g[i]],
                                   "pred": {c: LETTERS[pred[c][i]] for c in ["B", "F", "FQ", "RQ", "L", "RR", "LS", "LM"] if c in C}, "p0_group": g0[i] or "(B correct or changed under silence)",
                                   "consistent_over_rotations": {c: bool(len(set(rows[j]["perm"][pred[c][j]] for j in np.flatnonzero(item == item[i]))) == 1) for c in ["B", y]}})
    out["cases"] = cases
    json.dump(out, open(os.path.join(ROOT, "results", f"score_{tag}.json"), "w"), indent=1, ensure_ascii=False)
    print(f"{tag}: " + " | ".join(f"{c} {v['acc_item']:.2f}" for c, v in out["conditions"].items()))
    print("   " + " | ".join(f"{n} {v['delta_pp']:+.2f} [{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}] p={v['p_signflip']:.3g}" + (f" holm={v['p_holm']:.3g}" if "p_holm" in v else "") for n, v in comps.items() if n in HOLM or n in ["L-B", "F-B", "FQ-FN", "L-LS", "L-LM", "L-LN", "L-RQ"]))
    print("   decision:", dec)

if __name__ == "__main__":
    for tag in (sys.argv[1:] or CFG["models_run_order"]): main(tag)
