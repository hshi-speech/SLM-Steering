"""P0 (offline, TFO-01 caches): when real audio and silence pick the same wrong answer, does real audio still raise the gold
candidate's relative score?  results/p0_<tag>.json, results/p0_rows_<tag>.npz (fixed groups for P1/P2 tracking)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo3.common import CFG, items, load_perm_logits, rows_for, masked_argmax, logsoftmax_valid, per_item_mean, LETTERS, ROOT
from tfo3.stats import cluster_bootstrap_mean

TAU = CFG["p0"]["threshold_main"]; TAUS = [TAU] + CFG["p0"]["threshold_sensitivity"]
CELLS = ["text_kept", "audio_broke", "audio_fixed", "ignored", "misheard"]

def cell_of(s, a, g):
    if s == g and a == g: return "text_kept"
    if s == g: return "audio_broke"
    if a == g: return "audio_fixed"
    return "ignored" if a == s else "misheard"

def group_of(d, tau):
    return "support_up" if d > tau else ("support_down" if d < -tau else "support_flat")

def rank_of(z, K, g):  # 1 = top among valid letters
    return int(1 + (np.asarray(z[:K]) > z[g]).sum())

def wmean(v, w): return float(np.sum(v * w) / np.sum(w))

def main(tag):
    P = load_perm_logits(tag); rows = rows_for(); it = items(); R = len(rows)
    zX, zS, zM = P["LOG"]["audio"], P["LOG"]["silence"], P["LOG"]["mismatch"]
    K = np.array([r["K"] for r in rows]); g = np.array([r["gold_pos"] for r in rows]); item = np.array([r["item"] for r in rows]); rot = np.array([r["r"] for r in rows])
    a = np.array([masked_argmax(zX[i], K[i]) for i in range(R)]); s = np.array([masked_argmax(zS[i], K[i]) for i in range(R)]); mm = np.array([masked_argmax(zM[i], K[i]) for i in range(R)])
    cell = np.array([cell_of(s[i], a[i], g[i]) for i in range(R)])
    task = np.array([it[i]["task"] for i in item]); hashes = np.array([it[i]["audio_hash"] for i in item])
    idx = np.arange(R)
    mX = zX[idx, g] - zX[idx, a]; mS = zS[idx, g] - zS[idx, a]; mM = zM[idx, g] - zM[idx, a]
    dS = mX - mS; dM = mX - mM; gap = -mX
    rX = np.array([rank_of(zX[i], K[i], g[i]) for i in range(R)]); rS = np.array([rank_of(zS[i], K[i], g[i]) for i in range(R)])
    I = cell == "ignored"
    # content consistency of the X answer across rotations (per item)
    content = np.array([rows[i]["perm"][a[i]] for i in range(R)]); cons = np.zeros(R, bool)
    byit = {}
    for i in range(R): byit.setdefault(item[i], set()).add(content[i])
    for i in range(R): cons[i] = len(byit[item[i]]) == 1
    # stable same-wrong: all rotations ignored with the same wrong content under X (and S picks the same content)
    sc = np.array([rows[i]["perm"][s[i]] for i in range(R)]); stable = np.zeros(R, bool)
    for i_ in np.unique(item):
        rr = np.flatnonzero(item == i_)
        if I[rr].all() and len(set(content[rr])) == 1 and len(set(sc[rr])) == 1 and content[rr][0] == sc[rr][0]: stable[rr] = True
    # item weights within I
    w = np.zeros(R); cnt = np.bincount(item[I], minlength=len(it))
    w[I] = 1.0 / cnt[item[I]]
    out = {"tag": tag, "model": CFG["models"][tag]["hf"], "rows": R, "items": len(it), "tau_main": TAU,
           "cells_rows": {c: int((cell == c).sum()) for c in CELLS}, "cells_items_r0": {c: int(((cell == c) & (rot == 0)).sum()) for c in CELLS},
           "same_wrong": {"rows": int(I.sum()), "items": int(len(np.unique(item[I]))), "stable_rows": int(stable.sum()), "stable_items": int(len(np.unique(item[stable])))}}
    def summarise(mask, label):
        v = dS[mask]; vm = dM[mask]; ww = w[mask]
        if mask.sum() == 0: return {"rows": 0}
        d = {"rows": int(mask.sum()), "items": int(len(np.unique(item[mask]))),
             "dS_mean_item_weighted": wmean(v, ww), "dS_median": float(np.median(v)), "dM_mean_item_weighted": wmean(vm, ww), "dM_median": float(np.median(vm)),
             "frac_dS_pos": wmean((v > 0).astype(float), ww), "frac_dM_pos": wmean((vm > 0).astype(float), ww), "frac_both_pos": wmean(((v > 0) & (vm > 0)).astype(float), ww),
             "gap_to_flip_mean": wmean(gap[mask], ww), "gap_to_flip_median": float(np.median(gap[mask])),
             "frac_gap_below_dS_up": wmean(((v > TAU) & (gap[mask] < v)).astype(float), ww),
             "gold_rank_improved": wmean((rX[mask] < rS[mask]).astype(float), ww), "gold_rank_worsened": wmean((rX[mask] > rS[mask]).astype(float), ww),
             "gold_rank_X_mean": wmean(rX[mask].astype(float), ww), "gold_rank_S_mean": wmean(rS[mask].astype(float), ww),
             "dS_quantiles": {q: float(np.percentile(v, q)) for q in [5, 25, 50, 75, 95]}, "groups": {}}
        for tau in TAUS:
            gr = np.array([group_of(x, tau) for x in v]); d["groups"][str(tau)] = {k: wmean((gr == k).astype(float), ww) for k in ["support_up", "support_flat", "support_down"]}
            d["groups"][str(tau)]["rows"] = {k: int((gr == k).sum()) for k in ["support_up", "support_flat", "support_down"]}
        # cluster bootstrap CI for frac up at tau main (per-item mean of indicator, cluster = audio hash)
        gr = np.array([group_of(x, TAU) for x in v]); ids = np.unique(item[mask])
        pi = per_item_mean((gr == "support_up").astype(float), item[mask], len(it))[ids]; cl = np.array([it[i]["audio_hash"] for i in ids])
        d["frac_up_ci95"] = cluster_bootstrap_mean(pi, cl)[1:]
        pi = per_item_mean((v > 0).astype(float), item[mask], len(it))[ids]; d["frac_dS_pos_ci95"] = cluster_bootstrap_mean(pi, cl)[1:]
        pi = per_item_mean(((v > 0) & (vm > 0)).astype(float), item[mask], len(it))[ids]; d["frac_both_pos_ci95"] = cluster_bootstrap_mean(pi, cl)[1:]
        return d
    out["same_wrong_all"] = summarise(I, "all"); out["same_wrong_stable"] = summarise(stable, "stable"); out["same_wrong_unstable"] = summarise(I & ~stable, "unstable")
    out["by_task"] = {t: summarise(I & (task == t), t) for t in ["sound", "music", "speech"]}
    out["by_letter_a"] = {LETTERS[l]: summarise(I & (a == l), l) for l in range(4) if (I & (a == l)).sum() > 0}
    out["by_gold_letter"] = {LETTERS[l]: summarise(I & (g == l), l) for l in range(4) if (I & (g == l)).sum() > 0}
    out["by_rotation_consistency"] = {"consistent_content_all_rotations": summarise(I & cons, "cons"), "inconsistent": summarise(I & ~cons, "incons")}
    out["by_rotation"] = {str(r): summarise(I & (rot == r), r) for r in range(4)}
    # ---- full control over silence-wrong rows with the silence prediction as reference
    SW = s != g
    dSp = (zX[idx, g] - zX[idx, s]) - (zS[idx, g] - zS[idx, s])
    ctrl = {}
    for name, m in [("silence_wrong_all", SW), ("outcome_fixed (a==g)", SW & (a == g)), ("outcome_same_wrong (a==s)", SW & (a == s)), ("outcome_other_wrong", SW & (a != s) & (a != g))]:
        ctrl[name] = {"rows": int(m.sum()), "items": int(len(np.unique(item[m]))), "dS_ref_silence_mean": float(dSp[m].mean()), "median": float(np.median(dSp[m])), "frac_pos": float((dSp[m] > 0).mean())}
    out["control_silence_reference"] = ctrl
    # gold log-odds vs the rest, all rows, by cell
    def lo(z, i):
        ls = logsoftmax_valid(z[i], K[i]); p = np.exp(ls[g[i]]); return float(ls[g[i]] - np.log(max(1 - p, 1e-9)))
    loX = np.array([lo(zX, i) for i in range(R)]); loS = np.array([lo(zS, i) for i in range(R)]); dlo = loX - loS
    out["gold_logodds_delta_by_cell"] = {}
    for c in ["all"] + CELLS:
        m = np.ones(R, bool) if c == "all" else (cell == c)
        ids = np.unique(item[m]); pi = per_item_mean(dlo[m], item[m], len(it))[ids]; cl = np.array([it[i]["audio_hash"] for i in ids])
        mean, lo_, hi_ = cluster_bootstrap_mean(pi, cl)
        out["gold_logodds_delta_by_cell"][c] = {"rows": int(m.sum()), "mean_item": mean, "ci95": [lo_, hi_], "frac_pos": float((dlo[m] > 0).mean())}
    # ---- debiased (fixed silence prior, label-free)
    pr = np.zeros((R, 8)); valid = np.arange(8)[None] < K[:, None]
    for i in range(R): pr[i, :K[i]] = np.exp(logsoftmax_valid(zS[i], K[i]))
    prior = (pr * valid).sum(0) / np.maximum(valid.sum(0), 1); prior = np.where(valid.sum(0) > 0, prior, 1.0)
    def deb_pred(z):
        return np.array([int((logsoftmax_valid(z[i], K[i]) - np.log(prior[:K[i]] / prior[:K[i]].sum())).argmax()) for i in range(R)])
    ad, sd = deb_pred(zX), deb_pred(zS); Id = (ad == sd) & (ad != g)
    mXd = zX[idx, g] - zX[idx, ad]; mSd = zS[idx, g] - zS[idx, ad]; dSd = mXd - mSd; mMd = zM[idx, g] - zM[idx, ad]; dMd = mXd - mMd
    wd = np.zeros(R); cntd = np.bincount(item[Id], minlength=len(it)); wd[Id] = 1.0 / cntd[item[Id]]
    grd = np.array([group_of(x, TAU) for x in dSd[Id]])
    out["debiased_same_wrong"] = {"prior_silence": prior[:4].round(4).tolist(), "rows": int(Id.sum()), "items": int(len(np.unique(item[Id]))), "dS_mean_item_weighted": wmean(dSd[Id], wd[Id]),
                                  "frac_dS_pos": wmean((dSd[Id] > 0).astype(float), wd[Id]), "frac_both_pos": wmean(((dSd[Id] > 0) & (dMd[Id] > 0)).astype(float), wd[Id]),
                                  "groups": {k: wmean((grd == k).astype(float), wd[Id]) for k in ["support_up", "support_flat", "support_down"]}}
    # ---- cross-rotation content aggregation (K forwards)
    CX = {}; CS = {}; CM = {}
    for i in range(R):
        for Z, D in [(zX, CX), (zS, CS), (zM, CM)]:
            ls = logsoftmax_valid(Z[i], K[i]); d = D.setdefault(item[i], np.zeros(8))
            for pos in range(K[i]): d[rows[i]["perm"][pos]] += ls[pos]
    agg = {"items_same_wrong": 0, "dS": [], "dM": []}
    for i_ in CX:
        Ki = it[i_]["K"]; g0 = it[i_]["gold_orig"]; ai = int(np.argmax(CX[i_][:Ki])); si = int(np.argmax(CS[i_][:Ki]))
        if ai == si != g0:
            agg["items_same_wrong"] += 1
            agg["dS"].append(((CX[i_][g0] - CX[i_][ai]) - (CS[i_][g0] - CS[i_][ai])) / Ki); agg["dM"].append(((CX[i_][g0] - CX[i_][ai]) - (CM[i_][g0] - CM[i_][ai])) / Ki)
    v = np.array(agg["dS"]); vm = np.array(agg["dM"])
    out["content_aggregated_same_wrong"] = {"items": agg["items_same_wrong"], "dS_mean": float(v.mean()), "dS_median": float(np.median(v)), "frac_dS_pos": float((v > 0).mean()), "frac_both_pos": float(((v > 0) & (vm > 0)).mean()),
                                            "groups": {k: float(np.mean([group_of(x, TAU) == k for x in v])) for k in ["support_up", "support_flat", "support_down"]}, "note": "per-rotation-average scale"}
    # ---- fixed groups for P1/P2 tracking
    grp = np.array(["" for _ in range(R)], dtype=object)
    for i in np.flatnonzero(I): grp[i] = group_of(dS[i], TAU)
    np.savez(os.path.join(ROOT, "results", f"p0_rows_{tag}.npz"), row=idx, item=item, r=rot, K=K, gold=g, a=a, s=s, m=mm, cell=cell.astype(str), group=grp.astype(str), dS=dS, dM=dM, gap=gap, stable=stable, cons=cons, dlo=dlo)
    json.dump(out, open(os.path.join(ROOT, "results", f"p0_{tag}.json"), "w"), indent=1, ensure_ascii=False)
    sw = out["same_wrong_all"]
    print(f"{tag}: same-wrong rows {sw['rows']} items {sw['items']} | dS mean {sw['dS_mean_item_weighted']:+.3f} median {sw['dS_median']:+.3f} | frac dS>0 {sw['frac_dS_pos']:.3f} both>0 {sw['frac_both_pos']:.3f} | groups(0.10) {sw['groups']['0.1']} | gap median {sw['gap_to_flip_median']:.2f} | rank improved {sw['gold_rank_improved']:.3f}")

if __name__ == "__main__":
    for tag in (sys.argv[1:] or CFG["models_run_order"]): main(tag)
