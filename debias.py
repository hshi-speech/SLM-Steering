"""Part 3: position bias under audio / silence / mismatch, and label-free prior debiasing (PriDe-style), from TFO-01 formal caches."""
import sys, json, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo2.common import CFG, items, load_perm_logits, LETTERS, ROOT
sys.path.insert(0, os.path.join(ROOT, "..", "TFO-01"))
from tfo.stats import cluster_bootstrap_diff, cluster_bootstrap_mean

def logsoftmax_valid(x, K):
    z = x[:K] - x[:K].max(); z = z - np.log(np.exp(z).sum()); return z

def per_item_mean(vals, item_ids):
    d = {}
    for v, i in zip(vals, item_ids): d.setdefault(i, []).append(v)
    ids = sorted(d); return np.array([np.mean(d[i]) for i in ids]), ids

def main(tag):
    P = load_perm_logits(tag); rows = P["rows"]; it = items(); R = len(rows)
    item_ids = np.array([r["item"] for r in rows]); K = np.array([r["K"] for r in rows]); gold = np.array([r["gold_pos"] for r in rows])
    perm = [r["perm"] for r in rows]; hashes = np.array([it[r["item"]]["audio_hash"] for r in rows])
    out = {"tag": tag, "model": P["meta"] and CFG["models"][tag]["hf"], "n_rows": R, "n_items": len(set(item_ids.tolist()))}
    # ---- bias measures per condition
    preds = {}; probs = {}
    for c in P["conds"]:
        L = P["LOG"][c]; pr = np.zeros((R, 8)); pd = np.zeros(R, int)
        for i in range(R):
            ls = logsoftmax_valid(L[i], K[i]); pr[i, :K[i]] = np.exp(ls); pd[i] = int(ls.argmax())
        preds[c] = pd; probs[c] = pr
        marg = np.bincount(pd, minlength=8)[:4] / (K == 4).sum() if True else None
        marg4 = np.bincount(pd[K == 4], minlength=4)[:4] / (K == 4).sum()
        ent = float(-(marg4[marg4 > 0] * np.log(marg4[marg4 > 0])).sum() / np.log(4))
        acc = float((pd == gold).mean())
        # rotation consistency
        content = np.array([perm[i][pd[i]] for i in range(R)])
        by_item = {}
        for i in range(R): by_item.setdefault(item_ids[i], []).append((pd[i], content[i]))
        n_items = len(by_item)
        consistent = sum(len({c_ for _, c_ in v}) == 1 for v in by_item.values()) / n_items
        pure_letter = sum(len({l for l, _ in v}) == 1 and len({c_ for _, c_ in v}) > 1 for v in by_item.values()) / n_items
        n_distinct = float(np.mean([len({c_ for _, c_ in v}) for v in by_item.values()]))
        gold_letter_acc_by_pos = {LETTERS[p]: float((pd[gold == p] == p).mean()) for p in range(4)}
        out[f"bias_{c}"] = {"acc_rows": acc, "letter_marginal_K4": marg4.round(4).tolist(), "marginal_entropy_norm": ent,
                            "rotation_consistency": consistent, "pure_letter_rate": pure_letter, "mean_distinct_contents": n_distinct,
                            "acc_by_gold_position": gold_letter_acc_by_pos}
    # ---- native per-item accuracy (mean over rotations)
    nat_rows = (preds["audio"] == gold).astype(float); nat_item, ids = per_item_mean(nat_rows, item_ids)
    clus = np.array([it[i]["audio_hash"] for i in ids])
    out["native"] = {"acc": float(nat_item.mean())}
    # ---- full permutation aggregation (K forwards per item): soft average of log-probs by content, and hard vote
    soft_pred = {}; hard_pred = {}
    for i in range(R):
        ls = logsoftmax_valid(P["LOG"]["audio"][i], K[i]); d = soft_pred.setdefault(item_ids[i], np.zeros(8)); 
        for pos in range(K[i]): d[perm[i][pos]] += ls[pos]
        hv = hard_pred.setdefault(item_ids[i], np.zeros(8)); hv[perm[i][preds["audio"][i]]] += 1
    g0 = {i: it[i]["gold_orig"] for i in ids}
    soft_acc = np.array([float(np.argmax(soft_pred[i][:it[i]["K"]]) == g0[i]) for i in ids])
    # hard vote: ties broken by soft score
    hard_acc = []
    for i in ids:
        hv = hard_pred[i][:it[i]["K"]]; best = np.flatnonzero(hv == hv.max()); pick = best[np.argmax(soft_pred[i][best])] if len(best) > 1 else best[0]
        hard_acc.append(float(pick == g0[i]))
    hard_acc = np.array(hard_acc)
    for name, v in [("perm_soft_average", soft_acc), ("perm_hard_vote", hard_acc)]:
        d, lo, hi, _ = cluster_bootstrap_diff(nat_item, v, clus)
        out[name] = {"acc": float(v.mean()), "delta_vs_native": d, "ci95": [lo, hi], "forwards_per_item": "K (not a single-pass method)"}
    # ---- label-free prior debiasing
    rng = np.random.default_rng(0)
    uniq_items = np.array(ids)
    def prior_from(subset_items, cond):
        m = np.isin(item_ids, subset_items); pr = probs[cond][m]; valid = (np.arange(8)[None] < K[m][:, None])
        num = (pr * valid).sum(0); den = valid.sum(0); p = np.where(den > 0, num / np.maximum(den, 1), 1.0 / 4)
        return p / p.sum() * 1.0  # scale irrelevant for argmax of log p - log prior within valid letters? no: normalise over valid letters per row below
    def apply_prior(prior, cond="audio"):
        pd = np.zeros(R, int)
        for i in range(R):
            ls = logsoftmax_valid(P["LOG"][cond][i], K[i]); pri = prior[:K[i]] / prior[:K[i]].sum(); pd[i] = int((ls - np.log(pri)).argmax())
        return pd
    deb = {}
    for n_c in [20, 50, 100]:
        for pcond in ["audio", "silence"]:
            deltas = []; accs = []; base = []
            for rep in range(50):
                S = rng.choice(uniq_items, size=n_c, replace=False); prior = prior_from(S, pcond)
                pd = apply_prior(prior); ok = (pd == gold).astype(float)
                m_eval = ~np.isin(item_ids, S)
                a_i, _ = per_item_mean(ok[m_eval], item_ids[m_eval]); n_i, _ = per_item_mean(nat_rows[m_eval], item_ids[m_eval])
                accs.append(float(a_i.mean())); base.append(float(n_i.mean())); deltas.append(float(a_i.mean() - n_i.mean()))
            deb[f"n{n_c}_{pcond}prior"] = {"acc_mean": float(np.mean(accs)), "native_mean_same_items": float(np.mean(base)), "delta_mean": float(np.mean(deltas)),
                                           "delta_p5_p95": [float(np.percentile(deltas, 5)), float(np.percentile(deltas, 95))], "frac_subsets_positive": float(np.mean(np.array(deltas) > 0)),
                                           "forwards_per_item": 1, "labels_used": 0}
    # full-data prior (label-free, in-sample over all items) for both prior conditions, with cluster bootstrap
    for pcond in ["audio", "silence", "mismatch"]:
        prior = prior_from(uniq_items, pcond); pd = apply_prior(prior); ok = (pd == gold).astype(float); a_i, _ = per_item_mean(ok, item_ids)
        d, lo, hi, _ = cluster_bootstrap_diff(nat_item, a_i, clus)
        marg = np.bincount(pd[K == 4], minlength=4)[:4] / (K == 4).sum()
        deb[f"full_{pcond}prior"] = {"acc": float(a_i.mean()), "delta_vs_native": d, "ci95": [lo, hi], "prior": prior[:4].round(4).tolist(), "pred_marginal_K4": marg.round(4).tolist(),
                                     "forwards_per_item": 1, "labels_used": 0, "note": "prior estimated on all items (label-free, in-sample)"}
        if pcond == "audio": np.savez(os.path.join(ROOT, "results", f"debias_pred_{tag}.npz"), pred=pd, gold=gold, item=item_ids, r=np.array([r["r"] for r in rows]))
    # oracle letter-bias (uses labels) as the ceiling reference: grid over additive bias on 4 letters is expensive; use the label-based prior = gold letter marginal
    gm = np.bincount(gold[K == 4], minlength=4)[:4] / (K == 4).sum()
    out["gold_letter_marginal_K4"] = gm.round(4).tolist()
    out["debias"] = deb
    # by task for full audio prior
    prior = prior_from(uniq_items, "audio"); pd = apply_prior(prior); ok = (pd == gold).astype(float)
    tasks = np.array([it[r["item"]]["task"] for r in rows]); out["full_audioprior_by_task"] = {}
    for t in ["sound", "music", "speech"]:
        m = tasks == t; a_i, _ = per_item_mean(ok[m], item_ids[m]); n_i, _ = per_item_mean(nat_rows[m], item_ids[m])
        out["full_audioprior_by_task"][t] = {"native": float(n_i.mean()), "debias": float(a_i.mean()), "delta": float(a_i.mean() - n_i.mean())}
    json.dump(out, open(os.path.join(ROOT, "results", f"debias_{tag}.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k.startswith("bias_") or k in ["native", "perm_soft_average", "perm_hard_vote"]}, indent=1)[:3000])
    print("debias:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ["acc", "acc_mean", "delta_mean", "delta_vs_native", "ci95", "delta_p5_p95", "frac_subsets_positive"]} for k, v in deb.items()}, indent=1))

if __name__ == "__main__":
    for tag in (sys.argv[1:] or list(CFG["models"])): main(tag)
