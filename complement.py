"""Section B: complementarity between inference paths and the reachable (oracle) range. results/complement_<tag>.json"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo4.data import Logits, gold_positions, items_meta, per_item_mean, item_weights, CFG, POOL, ROOT, pos_of, cluster_bootstrap_diff
from tfo4.rules import argmax_valid

def main(tag):
    D = Logits(tag); g = gold_positions(); it = items_meta(); R = D.R; N = 1000; item = D.item; K = D.K
    task_i = np.array([m["task"] for m in it]); clus_i = np.array([m["audio_hash"] for m in it]); K_i = np.array([m["K"] for m in it]); cnt_i = np.zeros(N, bool)
    for rw in D.rows: cnt_i[rw["item"]] = rw["is_count"]
    gold_orig = np.array([m["gold_orig"] for m in it])
    paths = [c for c in POOL if c != "B"]; extra = ["B_dup"]
    ok = {c: (D.A[c] == g) for c in list(D.A)}; piB = per_item_mean(ok["B"], item); accB = piB.mean()
    rankg_B = np.array([1 + int((D.Z["B"][i, :K[i]] > D.Z["B"][i, g[i]]).sum()) for i in range(R)])
    out = {"tag": tag, "rows": R, "acc_B_item": accB * 100, "B_topk_coverage_item": {f"top{k}": per_item_mean(rankg_B <= k, item).mean() * 100 for k in [1, 2, 3]}, "paths": {}, "pool": POOL}
    def matrix(P):
        a = D.A["B"]; b = D.A[P]; m = {"both_right": ok["B"] & ok[P], "B_only_right": ok["B"] & ~ok[P], "P_only_right": ~ok["B"] & ok[P], "both_wrong_same": ~ok["B"] & ~ok[P] & (a == b), "both_wrong_diff": ~ok["B"] & ~ok[P] & (a != b)}
        return {k: {"rows": int(v.sum()), "item_pct": per_item_mean(v, item).mean() * 100} for k, v in m.items()}
    fixsets = {}; breaksets = {}
    for P in paths + extra:
        a = D.A["B"]; b = D.A[P]; fix = ~ok["B"] & ok[P]; brk = ok["B"] & ~ok[P]; fixsets[P] = fix; breaksets[P] = brk
        rank_b = np.array([1 + int((D.Z["B"][i, :K[i]] > D.Z["B"][i, b[i]]).sum()) for i in range(R)])
        orc = ok["B"] | ok[P]; pi_or = per_item_mean(orc, item); dlt, lo, hi = cluster_bootstrap_diff(piB, pi_or, clus_i, n_boot=10000)
        out["paths"][P] = {"disagree_rows": int((a != b).sum()), "disagree_item_pct": per_item_mean(a != b, item).mean() * 100, "matrix": matrix(P), "acc_item": per_item_mean(ok[P], item).mean() * 100,
                           "oracle_B_or_P_item": pi_or.mean() * 100, "oracle_gain_pp": dlt * 100, "oracle_gain_ci95": [lo * 100, hi * 100],
                           "fix_rows_by_B_rank_of_b": {"rank2": int((fix & (rank_b == 2)).sum()), "rank3plus": int((fix & (rank_b >= 3)).sum())},
                           "fix_gain_pp_by_B_rank_of_b": {"rank2": per_item_mean(fix & (rank_b == 2), item).mean() * 100, "rank3plus": per_item_mean(fix & (rank_b >= 3), item).mean() * 100},
                           "by_task": {t: {"disagree_rows": int(((a != b) & (task_i[item] == t)).sum()), "fix": int((fix & (task_i[item] == t)).sum()), "break": int((brk & (task_i[item] == t)).sum()), "oracle_gain_pp": (pi_or[task_i == t].mean() - piB[task_i == t].mean()) * 100, "items": int((task_i == t).sum())} for t in ["sound", "music", "speech"]},
                           "by_count": {k: {"disagree_rows": int(((a != b) & (cnt_i[item] == v)).sum()), "fix": int((fix & (cnt_i[item] == v)).sum()), "break": int((brk & (cnt_i[item] == v)).sum()), "oracle_gain_pp": (pi_or[cnt_i == v].mean() - piB[cnt_i == v].mean()) * 100, "items": int((cnt_i == v).sum())} for k, v in [("count", True), ("non_count", False)]},
                           "by_K": {int(k): {"disagree_rows": int(((a != b) & (K == k)).sum()), "fix": int((fix & (K == k)).sum()), "break": int((brk & (K == k)).sum()), "oracle_gain_pp": (pi_or[K_i == k].mean() - piB[K_i == k].mean()) * 100, "items": int((K_i == k).sum())} for k in [2, 4, 5, 8]}}
    # Jaccard of fix sets, unique fixes, common breaks
    J = {}
    for P1 in paths:
        for P2 in paths:
            u = (fixsets[P1] | fixsets[P2]).sum(); J[f"{P1}|{P2}"] = float((fixsets[P1] & fixsets[P2]).sum() / u) if u else None
    uniq = {P: int((fixsets[P] & ~np.any([fixsets[Q] for Q in paths if Q != P], axis=0)).sum()) for P in paths}
    brk_all = np.all([breaksets[P] for P in paths], axis=0); brk_major = np.sum([breaksets[P] for P in paths], axis=0) >= 4
    out["fix_jaccard"] = J; out["unique_fix_rows"] = uniq; out["common_breaks"] = {"broken_by_all_7_paths": int(brk_all.sum()), "broken_by_at_least_4": int(brk_major.sum()), "shared_with_L": {P: int((breaksets[P] & breaksets["L"]).sum()) for P in paths if P != "L"}, "B_correct_rows": int(ok["B"].sum())}
    # pool oracle and random-order cumulative curve
    pool_or = np.any([ok[c] for c in POOL], axis=0); out["oracle_pool_item"] = per_item_mean(pool_or, item).mean() * 100
    rng = np.random.default_rng(CFG["seeds"]["oracle_orders"]); curves = []
    for _ in range(CFG["stats"]["oracle_random_orders"]):
        order = rng.permutation(paths); cur = ok["B"].copy(); vals = [per_item_mean(cur, item).mean() * 100]
        for P in order: cur = cur | ok[P]; vals.append(per_item_mean(cur, item).mean() * 100)
        curves.append(vals)
    curves = np.array(curves); out["oracle_random_order_curve"] = {"n_paths": list(range(1, len(paths) + 2)), "mean": curves.mean(0).tolist(), "p5": np.percentile(curves, 5, axis=0).tolist(), "p95": np.percentile(curves, 95, axis=0).tolist()}
    # controls with equal path counts: option rotations of B (content-mapped), numeric repeat, random pick
    byitem = {}
    for i, rw in enumerate(D.rows): byitem.setdefault(rw["item"], {})[rw["r"]] = rw["perm"][D.A["B"][i]]
    rot_curve = {}
    for n in range(1, 5):
        vals = []
        for i_ in range(N):
            Ki = K_i[i_]; nn = min(n, Ki); hits = []
            for r0 in range(Ki):
                conts = {byitem[i_][(r0 + k) % Ki] for k in range(nn)}; hits.append(gold_orig[i_] in conts)
            vals.append(np.mean(hits))
        rot_curve[n] = float(np.mean(vals) * 100)
    out["oracle_rotations_of_B"] = {"n_rotations": rot_curve, "note": "oracle over n consecutive option rotations of the same B prompt (content-mapped), averaged over the starting rotation; n=1 equals B"}
    expect_rand = per_item_mean(ok["B"] + (~ok["B"]) / K, item).mean() * 100
    sims = []
    for s in range(1000):
        rr = np.random.default_rng(100 + s); pick = np.array([rr.integers(0, K[i]) for i in range(R)]); sims.append(per_item_mean(ok["B"] | (pick == g), item).mean() * 100)
    out["oracle_B_or_random_option"] = {"expected": expect_rand, "sim_mean": float(np.mean(sims)), "sim_sd": float(np.std(sims))}
    out["oracle_B_or_B_dup"] = out["paths"]["B_dup"]["oracle_B_or_P_item"]
    # ---- view 2: fixed-prior debiased preds for every pool path
    Adeb = {c: argmax_valid(D.debiased(c), K) for c in POOL}; okd = {c: Adeb[c] == g for c in POOL}; piBd = per_item_mean(okd["B"], item)
    v2 = {"acc_B_deb_item": piBd.mean() * 100, "paths": {}}
    for P in paths:
        orc = okd["B"] | okd[P]; v2["paths"][P] = {"disagree_rows": int((Adeb["B"] != Adeb[P]).sum()), "fix": int((~okd["B"] & okd[P]).sum()), "break": int((okd["B"] & ~okd[P]).sum()), "oracle_gain_pp": (per_item_mean(orc, item).mean() - piBd.mean()) * 100}
    v2["oracle_pool_item"] = per_item_mean(np.any([okd[c] for c in POOL], axis=0), item).mean() * 100
    out["view_debiased"] = v2
    # ---- view 3: K-rotation content aggregation (item level)
    S = {c: D.content_scores(c) for c in POOL}; predI = {c: np.array([int(np.argmax(S[c][i_][:K_i[i_]])) for i_ in range(N)]) for c in POOL}; okI = {c: predI[c] == gold_orig for c in POOL}
    v3 = {"acc_B_agg_item": okI["B"].mean() * 100, "paths": {}}
    for P in paths:
        v3["paths"][P] = {"disagree_items": int((predI["B"] != predI[P]).sum()), "fix_items": int((~okI["B"] & okI[P]).sum()), "break_items": int((okI["B"] & ~okI[P]).sum()), "oracle_gain_pp": (np.mean(okI["B"] | okI[P]) - okI["B"].mean()) * 100}
    v3["oracle_pool_item"] = np.mean(np.any([okI[c] for c in POOL], axis=0)) * 100
    out["view_content_aggregated"] = v3
    # ---- original disagreement set with fixed candidates (B vs L): do debiased / aggregated scores prefer b?
    a = D.A["B"]; b = D.A["L"]; dis = a != b; idx = np.arange(R); u = ok["L"].astype(int) - ok["B"].astype(int)
    deb = D.debiased("B"); pref_deb = deb[idx, b] > deb[idx, a]
    pref_agg = np.array([S["B"][D.rows[i]["item"]][D.rows[i]["perm"][b[i]]] > S["B"][D.rows[i]["item"]][D.rows[i]["perm"][a[i]]] for i in range(R)])
    def follow(pref):
        m = dis & pref; return {"rows_prefer_b": int(m.sum()), "fix": int((m & (u == 1)).sum()), "break": int((m & (u == -1)).sum()), "ww": int((m & (u == 0)).sum()), "net": int((m & (u == 1)).sum()) - int((m & (u == -1)).sum())}
    out["fixed_candidate_recheck_BL"] = {"disagree_rows": int(dis.sum()), "u_counts": {"fix": int((dis & (u == 1)).sum()), "break": int((dis & (u == -1)).sum()), "ww": int((dis & (u == 0)).sum())}, "debiased_B_prefers_b": follow(pref_deb), "aggregated_B_prefers_b": follow(pref_agg)}
    # history (aligned, same model, same rows): previous rounds' headline deltas, read from their result files
    hist = {}
    try:
        s1 = json.load(open(os.path.join(ROOT, "..", "TFO-01", "results", f"score_fml_{tag}.json"))); hist["TFO-01 main rule (intermediate-layer lens)"] = {"delta_pp": s1["methods"]["main"]["delta_pp"], "ci95": s1["methods"]["main"]["ci95"], "forwards": 1}
    except Exception as e: hist["TFO-01"] = {"error": str(e)}
    try:
        s2 = json.load(open(os.path.join(ROOT, "..", "TFO-02", "results", f"debias_{tag}.json")))["debias"]; hist["TFO-02 silence-prior debias"] = {"delta_pp": s2["full_silenceprior"]["delta_vs_native"] * 100, "ci95": [x * 100 for x in s2["full_silenceprior"]["ci95"]], "forwards": 1}; hist["TFO-02 audio-prior debias"] = {"delta_pp": s2["full_audioprior"]["delta_vs_native"] * 100, "ci95": [x * 100 for x in s2["full_audioprior"]["ci95"]], "forwards": 1}
    except Exception as e: hist["TFO-02"] = {"error": str(e)}
    try:
        s3 = json.load(open(os.path.join(ROOT, "..", "TFO-03", "results", f"score_{tag}.json")))["comparisons"]
        for n in ["L-B", "RR-B", "FQ-B"]: hist[f"TFO-03 {n}"] = {"delta_pp": s3[n]["delta_pp"], "ci95": s3[n]["ci95"], "forwards": 1}
    except Exception as e: hist["TFO-03"] = {"error": str(e)}
    out["history_same_rows"] = hist
    json.dump(out, open(os.path.join(ROOT, "results", f"complement_{tag}.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    pl = out["paths"]["L"]
    print(f"{tag}: B {accB*100:.2f} top2 {out['B_topk_coverage_item']['top2']:.1f} top3 {out['B_topk_coverage_item']['top3']:.1f} | L: disagree {pl['disagree_rows']} fix {pl['matrix']['P_only_right']['rows']} break {pl['matrix']['B_only_right']['rows']} oracle +{pl['oracle_gain_pp']:.2f} (rank2 {pl['fix_rows_by_B_rank_of_b']['rank2']} / rank3+ {pl['fix_rows_by_B_rank_of_b']['rank3plus']}) | pool oracle {out['oracle_pool_item']:.2f} | rot2 {rot_curve[2]:.2f} rot4 {rot_curve[4]:.2f} | B_dup oracle {out['oracle_B_or_B_dup']:.2f} | random {expect_rand:.2f}")
    print("   jaccard L|RR", round(J["L|RR"], 3), "L|FQ", round(J["L|FQ"], 3), "unique", uniq, "| deb view L gain", round(v2["paths"]["L"]["oracle_gain_pp"], 2), "| agg view L gain", round(v3["paths"]["L"]["oracle_gain_pp"], 2), "| recheck", out["fixed_candidate_recheck_BL"]["debiased_B_prefers_b"], out["fixed_candidate_recheck_BL"]["aggregated_B_prefers_b"])

if __name__ == "__main__":
    for tag in (sys.argv[1:] or CFG["models"]): main(tag)
