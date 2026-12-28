"""Section C: at B/P disagreement, do acoustic signals predict the utility of switching beyond ordinary confidence / consensus? results/signals_<tag>.json, results/signals_rows_<tag>_<P>.npz"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo4.data import Logits, gold_positions, items_meta, per_item_mean, item_weights, CFG, POOL, ROOT
from tfo4.signals import pair_quantities, strength
COV = CFG["stats"]["coverage_points"]

def auroc(s, y):
    """y in {0,1}; rank-based AUROC with ties = 0.5."""
    s = np.asarray(s, float); y = np.asarray(y, bool); m = np.isfinite(s); s, y = s[m], y[m]
    if y.sum() == 0 or (~y).sum() == 0: return None
    from scipy.stats import rankdata
    r = rankdata(s); return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))

def auprc(s, y):
    s = np.asarray(s, float); y = np.asarray(y, bool); m = np.isfinite(s); s, y = s[m], y[m]
    if y.sum() == 0: return None
    order = np.argsort(-s, kind="stable"); yy = y[order]; tp = np.cumsum(yy); prec = tp / np.arange(1, len(yy) + 1); return float((prec * yy).sum() / y.sum())

def wmean(v, w): return float(np.sum(v * w) / np.sum(w)) if np.sum(w) > 0 else None

def main(tag):
    D = Logits(tag); g = gold_positions(); it = items_meta(); R = D.R; N = 1000; item = D.item; K = D.K
    task_r = np.array([rw["task"] for rw in D.rows]); hashes = np.array([rw["audio_hash"] for rw in D.rows])
    ok = {c: (D.A[c] == g) for c in D.A}; piB = per_item_mean(ok["B"], item)
    out = {"tag": tag, "paths": {}}
    for P in ["L", "RR", "FQ"]:
        q = pair_quantities(D, P); dis = q["disagree"]; idx = np.flatnonzero(dis); n = len(idx)
        u = (ok[P].astype(int) - ok["B"].astype(int))[idx]; w = item_weights(dis, item)[idx]
        sig = {  # name -> (values on disagreement rows, needs_extra_forwards, family)
            "dS (d_B - d_B_S)": (q["dS"][idx], "B_S", "acoustic"), "d2S (d_P - d_PS)": (q["d2S"][idx], "LS/FQ_S", "acoustic"), "d2M (d_L - d_LM)": (q["d2M"][idx], "LM", "acoustic"),
            "dS01 (d_X - d_S, TFO-01)": (q["dS01"][idx], "S (TFO-01)", "acoustic"), "dM01 (d_X - d_M, TFO-01)": (q["dM01"][idx], "M (TFO-01)", "acoustic"),
            "d_P (L margin for b)": (q[f"d_{P}"][idx], "none beyond P", "conventional"), "-G (B gap)": (-q["G"][idx], "none", "conventional"), "-rank_b_B": (-q["rank_b_B"][idx].astype(float), "none", "conventional"),
            "-margin2_B": (-q["margin2_B"][idx], "none", "conventional"), "entropy_B": (q["entropy_B"][idx], "none", "conventional"), "conf_diff (p_P(b) - p_B(a))": (q["conf_diff"][idx], "none beyond P", "conventional"),
            "avg_pref (d_P + d_B)": (q["avg_pref"][idx], "none beyond P", "conventional"), "support_other (pool minus B,P)": (q["support_other"][idx], "6 pool paths", "consensus"), "consensus_all": (q["consensus_all"][idx], "7 pool paths", "consensus"),
            "cons_P_item (b content over rotations)": (q["cons_P_item"][idx], "K-1 rotations of P", "consensus"), "-cons_B_item (a content over rotations)": (-q["cons_B_item"][idx], "K-1 rotations of B", "consensus"),
            "cd_B (2d_B - d_B_S)": (q["cd_B"][idx], "B_S", "contrast"), "cd_P (2d_P - d_PS)": (q["cd_P"][idx] if np.ndim(q["cd_P"]) else np.full(n, np.nan), "LS/FQ_S", "contrast"),
            "d_B_S alone (neg control)": (q["d_B_S"][idx], "B_S", "negative_control"), "d_LS alone": (q["d_LS"][idx], "LS", "negative_control"), "d_LM alone": (q["d_LM"][idx], "LM", "negative_control"), "d_S alone (TFO-01)": (q["d_S"][idx], "S", "negative_control"),
            "d_B_dup - d_B (numeric)": ((q["d_B_dup"] - q["d_B"])[idx], "B_dup", "negative_control"),
            "prior_only (log prior a - log prior b)": ((np.log(D.prior)[q["a"]] - np.log(D.prior)[q["b"]])[idx], "none (one-off label-free prior)", "conventional")}
        rng = np.random.default_rng(7); rand = rng.random((200, n))
        def cov_curve(s):
            s = np.asarray(s, float); fin = np.isfinite(s); res = {}
            order = np.argsort(-np.where(fin, s, -np.inf), kind="stable")
            for c in COV:
                m = int(round(c * n)); sel = order[:m]; pr = D.A["B"].copy(); pr[idx[sel]] = D.A[P][idx[sel]]; o = (pr == g).astype(float)
                res[str(c)] = {"n": m, "fix": int((u[sel] == 1).sum()), "break": int((u[sel] == -1).sum()), "ww": int((u[sel] == 0).sum()), "net": int((u[sel] == 1).sum() - (u[sel] == -1).sum()), "delta_acc_item_pp": (per_item_mean(o, item).mean() - piB.mean()) * 100,
                              "ww_rate": float((u[sel] == 0).mean()) if m else None, "mean_u": float(u[sel].mean()) if m else None}
            return res
        S = {}
        for name, (v, extra, fam) in sig.items():
            v = np.asarray(v, float)
            S[name] = {"family": fam, "extra_forwards": extra, "n_finite": int(np.isfinite(v).sum()), "auroc_fix_vs_break": auroc(v[u != 0], u[u != 0] == 1), "auprc_fix_all": auprc(v, u == 1), "coverage": cov_curve(v),
                       "spearman_with_dS": None}
        # random reference for coverage curves
        rc = {str(c): {"net_mean": 0.0, "delta_acc_mean": 0.0} for c in COV}
        nets = {str(c): [] for c in COV}; dacc = {str(c): [] for c in COV}
        for k in range(200):
            cc = cov_curve(rand[k])
            for c in COV: nets[str(c)].append(cc[str(c)]["net"]); dacc[str(c)].append(cc[str(c)]["delta_acc_item_pp"])
        for c in COV: rc[str(c)] = {"net_mean": float(np.mean(nets[str(c)])), "net_sd": float(np.std(nets[str(c)])), "delta_acc_mean": float(np.mean(dacc[str(c)])), "delta_acc_sd": float(np.std(dacc[str(c)]))}
        S["random (200 orders)"] = {"family": "reference", "coverage": rc, "auroc_fix_vs_break": 0.5}
        # within-letter-pair AUROC: the letter prior is held fixed exactly (same a and b letters), weighted by fix x break pairs
        def within_pair(v):
            v = np.asarray(v, float); num = 0.0; den = 0.0; yy = (u == 1); mm = (u != 0) & np.isfinite(v)
            for pa in range(8):
                for pb in range(8):
                    m_ = mm & (q["a"][idx] == pa) & (q["b"][idx] == pb)
                    if yy[m_].sum() and (~yy[m_]).sum():
                        w_ = yy[m_].sum() * (~yy[m_]).sum(); num += w_ * auroc(v[m_], yy[m_]); den += w_
            return (num / den) if den else None
        wp = {name: within_pair(v) for name, (v, _, _) in sig.items()}
        res = {"n_disagree_rows": n, "n_items": int(len(np.unique(item[idx]))), "within_letter_pair_auroc": wp, "u_counts": {"fix": int((u == 1).sum()), "break": int((u == -1).sum()), "ww": int((u == 0).sum())}, "u_counts_item_weighted_pct": {"fix": wmean((u == 1).astype(float), w) * 100, "break": wmean((u == -1).astype(float), w) * 100, "ww": wmean((u == 0).astype(float), w) * 100},
               "signals": S}
        # direction agreement and content-following
        dS = q["dS"][idx]; dS01 = q["dS01"][idx]; dM01 = q["dM01"][idx]; d2S = q["d2S"][idx]; d2M = q["d2M"][idx]
        def agree(x, y):
            m = np.isfinite(x) & np.isfinite(y) & (x != 0) & (y != 0); return {"n": int(m.sum()), "same_sign_frac": float((np.sign(x[m]) == np.sign(y[m])).mean()) if m.any() else None}
        res["direction_agreement"] = {"dS vs dS01 (silence, two rounds)": agree(dS, dS01), "dS vs dM01 (silence vs mismatch)": agree(dS, dM01), "dS01 vs dM01": agree(dS01, dM01), "d2S vs d2M": agree(d2S, d2M), "dS vs d2S": agree(dS, d2S)}
        # does support follow content when letters change? same content pair in the item's other rotations
        byitem = {}
        for i, rw in enumerate(D.rows): byitem.setdefault(rw["item"], []).append(i)
        follow_dS = []; follow_dB = []
        for i in idx:
            ca, cb = q["cont_a"][i], q["cont_b"][i]; s0 = q["dS"][i]; b0 = q["d_B"][i]
            for j in byitem[D.item[i]]:
                if j == i: continue
                pa, pb = D.rows[j]["perm"].index(ca), D.rows[j]["perm"].index(cb)
                dBj = D.Z["B"][j, pb] - D.Z["B"][j, pa]; dSj = dBj - (D.Z["B_S"][j, pb] - D.Z["B_S"][j, pa])
                if s0 != 0 and dSj != 0: follow_dS.append(np.sign(s0) == np.sign(dSj))
                if b0 != 0 and dBj != 0: follow_dB.append(np.sign(b0) == np.sign(dBj))
        res["content_following_other_rotations"] = {"dS_same_sign_frac": float(np.mean(follow_dS)) if follow_dS else None, "n_pairs": len(follow_dS), "d_B_same_sign_frac": float(np.mean(follow_dB)) if follow_dB else None}
        # groups by dS sign x strength; by two-segment same-direction
        st = strength(dS); sign = np.where(dS > 0, "pos", np.where(dS < 0, "neg", "zero"))
        def grp(mask):
            return {"rows": int(mask.sum()), "items": int(len(np.unique(item[idx][mask]))), "mean_u_item_weighted": wmean(u[mask], w[mask]), "fix_pct": (wmean((u[mask] == 1).astype(float), w[mask]) or 0) * 100 if mask.any() else None, "break_pct": (wmean((u[mask] == -1).astype(float), w[mask]) or 0) * 100 if mask.any() else None, "ww_pct": (wmean((u[mask] == 0).astype(float), w[mask]) or 0) * 100 if mask.any() else None, "net_rows": int((u[mask] == 1).sum() - (u[mask] == -1).sum())}
        res["groups_dS"] = {f"{s_}/{t_}": grp((sign == s_) & (st == t_)) for s_ in ["pos", "zero", "neg"] for t_ in ["flat", "moderate", "strong"] if ((sign == s_) & (st == t_)).any()}
        res["groups_dS_sign"] = {s_: grp(sign == s_) for s_ in ["pos", "zero", "neg"]}
        if np.isfinite(d2S).any() and np.isfinite(d2M).any():
            same = (d2S > 0) & (d2M > 0); both_neg = (d2S <= 0) & (d2M <= 0); mixed = ~same & ~both_neg
            res["groups_two_segment"] = {"d2S>0 & d2M>0": grp(same), "mixed": grp(mixed), "both<=0": grp(both_neg)}
        # stratified matching: dS>0 vs dS<=0 within (rank bin x G tertile x d_P tertile); weights = stratum size; common support
        G = q["G"][idx]; dP = q[f"d_{P}"][idx]; rank = q["rank_b_B"][idx]
        def tert(v):
            qs = np.quantile(v, [1 / 3, 2 / 3]); return np.digitize(v, qs)
        strata_defs = {"rank x G x dP": np.array([f"r{min(r_, 3)}|G{a_}|d{b_}" for r_, a_, b_ in zip(rank, tert(G), tert(dP))]),
                       "+ task": np.array([f"r{min(r_, 3)}|G{a_}|d{b_}|{t_}" for r_, a_, b_, t_ in zip(rank, tert(G), tert(dP), task_r[idx])]),
                       "+ letter position of b": np.array([f"r{min(r_, 3)}|G{a_}|d{b_}|p{p_}" for r_, a_, b_, p_ in zip(rank, tert(G), tert(dP), q["b"][idx])]),
                       "+ consensus (support_other>0)": np.array([f"r{min(r_, 3)}|G{a_}|d{b_}|c{int(c_ > 0)}" for r_, a_, b_, c_ in zip(rank, tert(G), tert(dP), np.nan_to_num(q["support_other"][idx]))])}
        pos = dS > 0; res["matched"] = {}
        rng2 = np.random.default_rng(CFG["seeds"]["stratum_perm"])
        for sname, strata in strata_defs.items():
            def weighted_diff(posmask):
                num = 0.0; den = 0.0; common = 0; missing = []
                for s_ in np.unique(strata):
                    m = strata == s_; m1 = m & posmask; m0 = m & ~posmask
                    if m1.any() and m0.any(): num += m.sum() * (u[m1].mean() - u[m0].mean()); den += m.sum(); common += int(m.sum())
                    else: missing.append({"stratum": str(s_), "rows": int(m.sum()), "side_present": "dS>0" if m1.any() else "dS<=0", "mean_u": float(u[m].mean())})
                return (num / den if den else None), common, missing
            obs, common, missing = weighted_diff(pos)
            # cluster-wise permutation within strata: swap dS-sign labels between whole audio clusters of equal size inside a stratum
            null = []; testable_rows = 0; untestable = 0
            plan = []
            for s_ in np.unique(strata):
                m = np.flatnonzero(strata == s_); cl = hashes[idx][m]; sizes = {}
                for c_ in np.unique(cl): sizes.setdefault(int((cl == c_).sum()), []).append(c_)
                for sz, cls in sizes.items():
                    if len(cls) >= 2: plan.append((m, cl, cls)); testable_rows += sz * len(cls)
                    else: untestable += sz
            if plan:
                for _ in range(CFG["stats"]["stratum_permutations"]):
                    pp = pos.copy()
                    for m, cl, cls in plan:
                        perm = rng2.permutation(len(cls)); lab = {c_: pos[m][cl == c_][0] for c_ in cls}  # cluster label = its rows' labels (rows of one clip share dS sign only if same content pair; use per-row swap of whole clusters)
                        for src, dst in zip(cls, [cls[k] for k in perm]):
                            rows_src = m[cl == src]; rows_dst = m[cl == dst]; pp[rows_dst] = pos[rows_src][:len(rows_dst)]
                    v, _, _ = weighted_diff(pp); null.append(v if v is not None else 0.0)
                null = np.array(null); pval = float((np.abs(null) >= abs(obs) - 1e-12).mean()) if obs is not None else None
            else: pval = None
            res["matched"][sname] = {"weighted_mean_u_diff_pos_minus_nonpos": obs, "common_support_rows": common, "common_coverage_frac": common / n if n else None, "strata_missing_one_side": missing[:40], "n_strata_missing": len(missing),
                                     "perm_p_cluster_swap": pval, "perm_null_sd": float(np.std(null)) if plan else None, "testable_rows": testable_rows, "untestable_rows": untestable, "note": "untestable rows: strata where no two audio clusters share a size; never shuffled row-wise"}
        # cross-tabulation: rank bin x G tertile x dP tertile -> mean u for dS>0 and dS<=0
        tab = {}
        for rb in ["r2", "r3"]:
            for ga in range(3):
                for db in range(3):
                    key = f"{rb}|G{ga}|d{db}"; m = strata_defs["rank x G x dP"] == key
                    if not m.any(): continue
                    tab[key] = {"rows": int(m.sum()), "dS>0": {"rows": int((m & pos).sum()), "mean_u": float(u[m & pos].mean()) if (m & pos).any() else None}, "dS<=0": {"rows": int((m & ~pos).sum()), "mean_u": float(u[m & ~pos].mean()) if (m & ~pos).any() else None}}
        res["crosstab"] = tab; res["tertile_cuts"] = {"G": np.quantile(G, [1 / 3, 2 / 3]).tolist(), "d_P": np.quantile(dP, [1 / 3, 2 / 3]).tolist()}
        out["paths"][P] = res
        np.savez(os.path.join(ROOT, "results", f"signals_rows_{tag}_{P}.npz"), idx=idx, u=u, w=w, dS=dS, d2S=d2S, d2M=d2M, G=G, dP=dP, rank=rank, strata=strata_defs["rank x G x dP"], support_other=q["support_other"][idx], avg_pref=q["avg_pref"][idx], dS01=dS01, dM01=dM01)
        s_ = res["signals"]; mt = res["matched"]["rank x G x dP"]
        print(f"{tag}/{P}: n={n} u(+/-/0)={res['u_counts']} | AUROC dS {s_['dS (d_B - d_B_S)']['auroc_fix_vs_break']:.3f} d_P {s_['d_P (L margin for b)']['auroc_fix_vs_break']:.3f} -G {s_['-G (B gap)']['auroc_fix_vs_break']:.3f} avg_pref {s_['avg_pref (d_P + d_B)']['auroc_fix_vs_break']:.3f} support_other {s_['support_other (pool minus B,P)']['auroc_fix_vs_break']:.3f} d_BS alone {s_['d_B_S alone (neg control)']['auroc_fix_vs_break']:.3f} cd_B {s_['cd_B (2d_B - d_B_S)']['auroc_fix_vs_break']:.3f}" + (f" d2S {s_['d2S (d_P - d_PS)']['auroc_fix_vs_break']:.3f} d2M {s_['d2M (d_L - d_LM)']['auroc_fix_vs_break']:.3f}" if s_['d2M (d_L - d_LM)']['auroc_fix_vs_break'] else ""))
        print(f"   groups dS sign: {{k: (v['rows'], round(v['mean_u_item_weighted'],3)) for k,v in res['groups_dS_sign'].items()}} | matched diff {mt['weighted_mean_u_diff_pos_minus_nonpos']} common {mt['common_coverage_frac']:.2f} perm p {mt['perm_p_cluster_swap']} | cov25 dS net {s_['dS (d_B - d_B_S)']['coverage']['0.25']['net']} avg_pref {s_['avg_pref (d_P + d_B)']['coverage']['0.25']['net']} rand {s_['random (200 orders)']['coverage']['0.25']['net_mean']:.1f}".replace("{{", "{").replace("}}", "}"))
    json.dump(out, open(os.path.join(ROOT, "results", f"signals_{tag}.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

if __name__ == "__main__":
    for tag in (sys.argv[1:] or CFG["models"]): main(tag)
