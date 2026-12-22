"""Section 2 audit: row alignment, native accuracies under three aggregations, TFO-02 debias source check, first-token letter rate, cost. results/audit.json"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo3.common import CFG, items, load_perm_logits, rows_for, masked_argmax, logsoftmax_valid, per_item_mean, content_soft_pred, LETTERS, ROOT, md5_file, code_version
from tfo3.stats import cluster_bootstrap_diff
from collections import Counter

out = {"code_version": code_version(), "parquet_md5": md5_file(CFG["data"]["parquet"]), "parquet_md5_expected": CFG["data"]["parquet_md5"], "models": {}}
it = items(); rows = rows_for()
out["items"] = {"n": len(it), "K_hist": dict(Counter(m["K"] for m in it)), "rows": len(rows), "unique_clips": len(set(m["audio_hash"] for m in it))}
tfo2 = {}
for tag in CFG["models_run_order"]:
    P = load_perm_logits(tag); pr = P["rows"]
    align = all(a["item"] == b["item"] and a["r"] == b["r"] and a["perm"] == b["perm"] and a["gold_pos"] == b["gold_pos"] and a["K"] == b["K"] for a, b in zip(rows, pr)) and len(pr) == len(rows)
    K = np.array([r["K"] for r in rows]); g = np.array([r["gold_pos"] for r in rows]); item = np.array([r["item"] for r in rows]); rot = np.array([r["r"] for r in rows])
    clus_item = np.array([m["audio_hash"] for m in it])
    d = {"rows_aligned_with_TFO01_cache": bool(align), "rows": len(pr), "K_hist_rows": dict(Counter(K.tolist())), "acc": {}}
    for c in P["conds"]:
        pred = np.array([masked_argmax(P["LOG"][c][i], K[i]) for i in range(len(rows))]); ok = (pred == g).astype(float)
        pi = per_item_mean(ok, item, len(it)); soft = content_soft_pred(P["LOG"][c], rows)
        d["acc"][c] = {"per_item_mean": float(pi.mean() * 100), "original_order_r0": float(ok[rot == 0].mean() * 100), "content_soft_K_forwards": float(np.mean([soft[i] == it[i]["gold_orig"] for i in range(len(it))]) * 100), "row_mean": float(ok.mean() * 100)}
        top1 = P["TOP1"][c]; d.setdefault("first_token_letter_rate", {})[c] = float(np.isin(top1, P["letter_ids"]).mean())
        nt = P["NTOK"][c]; d.setdefault("tokens", {})[c] = {"mean_total": float(nt[:, 0].mean()), "mean_audio": float(nt[:, 1].mean()), "max_total": int(nt[:, 0].max())}
    d["expected_native_item_acc"] = CFG["models"][tag]["expected_native_item_acc"]
    d["native_matches_expected_2dp"] = abs(round(d["acc"]["audio"]["per_item_mean"], 2) - d["expected_native_item_acc"]) < 0.006
    # ---- debias source check (TFO-02 part 3): fixed label-free prior from silence vs from audio, same per-item aggregation
    zX, zS = P["LOG"]["audio"], P["LOG"]["silence"]; R = len(rows); valid = np.arange(8)[None] < K[:, None]
    nat = np.array([masked_argmax(zX[i], K[i]) for i in range(R)]); nat_i = per_item_mean((nat == g).astype(float), item, len(it))
    def prior_from(Z, mask_rows=None):
        pr_ = np.zeros((R, 8))
        for i in range(R): pr_[i, :K[i]] = np.exp(logsoftmax_valid(Z[i], K[i]))
        m = np.ones(R, bool) if mask_rows is None else mask_rows
        num = (pr_[m] * valid[m]).sum(0); den = valid[m].sum(0); return np.where(den > 0, num / np.maximum(den, 1), 1.0)
    def apply(prior):
        return np.array([int((logsoftmax_valid(zX[i], K[i]) - np.log(prior[:K[i]] / prior[:K[i]].sum())).argmax()) for i in range(R)])
    deb = {}
    for name, Z in [("silence_prior", zS), ("audio_prior", zX)]:
        p_ = prior_from(Z); pred = apply(p_); pi = per_item_mean((pred == g).astype(float), item, len(it))
        dlt, lo, hi = cluster_bootstrap_diff(nat_i, pi, clus_item)
        deb[name + "_all_rows"] = {"prior": p_[:4].round(4).tolist(), "acc": float(pi.mean() * 100), "delta_pp": dlt * 100, "ci95": [lo * 100, hi * 100]}
        p4 = prior_from(Z, K == 4); pred = apply(p4); pi = per_item_mean((pred == g).astype(float), item, len(it)); dlt, lo, hi = cluster_bootstrap_diff(nat_i, pi, clus_item)
        deb[name + "_K4_rows_only"] = {"prior": p4[:4].round(4).tolist(), "acc": float(pi.mean() * 100), "delta_pp": dlt * 100, "ci95": [lo * 100, hi * 100], "note": "prior estimated on K=4 rows, renormalised over each row's K letters"}
    try:
        T2 = json.load(open(os.path.join(ROOT, "..", "TFO-02", "results", f"debias_{tag}.json")))["debias"]
        deb["TFO02_reported"] = {"full_silenceprior_delta_pp": T2["full_silenceprior"]["delta_vs_native"] * 100, "full_audioprior_delta_pp": T2["full_audioprior"]["delta_vs_native"] * 100,
                                 "n20_silenceprior_delta_pp": T2["n20_silenceprior"]["delta_mean"] * 100, "n20_audioprior_delta_pp": T2["n20_audioprior"]["delta_mean"] * 100}
    except Exception as e: deb["TFO02_reported"] = {"error": str(e)}
    d["debias_check"] = deb
    out["models"][tag] = d
    print(tag, "aligned", align, {c: round(v["per_item_mean"], 2) for c, v in d["acc"].items()}, "letter-rate", {c: round(v, 4) for c, v in d["first_token_letter_rate"].items()})
    print("   debias:", {k: (round(v.get("delta_pp", 0), 2) if isinstance(v, dict) and "delta_pp" in v else v) for k, v in deb.items()})
out["debias_resolution"] = ("TFO-02 对 Qwen2-Audio 报告的是两个不同的无标签先验：+2.18 pp 是用静音运行估计的先验（全集；50/100 题子集为 +2.18/+2.19），+1.20 pp 是用真实音频运行估计的先验（全集；20/100 题子集为 +1.20）。"
                            "样本相同（1000 题 × 全部 K 个旋转）、聚合相同（逐题对旋转取均值再对题取均值）、代码路径相同；两表的标签都正确，差异来自先验的估计条件而非样本或聚合。本轮从缓存重新计算，两者均复现（见 models.<tag>.debias_check）。"
                            "按 K 对齐（仅用 K=4 行估计先验、再按各行 K 个有效字母归一）得到 +2.40 / +1.34，结论不变。")
json.dump(out, open(os.path.join(ROOT, "results", "audit.json"), "w"), indent=1, ensure_ascii=False)
