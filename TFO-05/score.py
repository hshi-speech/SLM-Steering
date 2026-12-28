"""TFO-05 scoring: every variant vs the TFO-03 baseline B under the controlled protocol. results/score_<tag>.json, results/holm.json"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo5.common import CFG, items, rows_for, masked_argmax, logsoftmax_valid, baseline_logits, gold_positions, per_item_mean, ROOT, TFO1, TFO4, LETTERS, cluster_bootstrap_diff, cluster_signflip_p, holm
import torch
NB, NP = 10000, 10000
H = CFG["methods"]["TCD"]["hyper"]

def main(tag):
    it = items(); rows = rows_for(); R = len(rows); N = 1000; g = gold_positions(); K = np.array([r["K"] for r in rows]); item = np.array([r["item"] for r in rows]); rot = np.array([r["r"] for r in rows])
    task_i = np.array([m["task"] for m in it]); clus_i = np.array([m["audio_hash"] for m in it]); calib = set()
    man = json.load(open(os.path.join(ROOT, "results", "manifest.json"))) if os.path.exists(os.path.join(ROOT, "results", "manifest.json")) else {}
    zB = baseline_logits(tag, "B"); zS = baseline_logits(tag, "B_S")
    def ls(Z): 
        out = np.full((R, 8), -np.inf)
        for i in range(R): out[i, :K[i]] = logsoftmax_valid(Z[i], K[i])
        return out
    def pred(Z): return np.array([masked_argmax(Z[i], K[i]) for i in range(R)])
    T1 = torch.load(os.path.join(TFO1, "cache", f"perm_{tag}.pt"), map_location="cpu", weights_only=False, mmap=True); zS01 = T1["LOG"]["silence"].float().numpy()
    valid = np.arange(8)[None] < K[:, None]; prs = np.zeros((R, 8))
    for i in range(R): prs[i, :K[i]] = np.exp(logsoftmax_valid(zS01[i], K[i]))
    prior = (prs * valid).sum(0) / np.maximum(valid.sum(0), 1); prior = np.where(valid.sum(0) > 0, prior, 1.0)
    def debias(Z):
        L = ls(Z); out = np.full((R, 8), -np.inf)
        for i in range(R): k = K[i]; pri = prior[:k] / prior[:k].sum(); out[i, :k] = L[i, :k] - np.log(pri)
        return out
    pB = pred(zB); okB = (pB == g).astype(float); piB = per_item_mean(okB, item); pBd = pred(debias(zB)); piBd = per_item_mean((pBd == g).astype(float), item)
    pS = pred(zS); sw_r0 = np.zeros(N, bool); sw_stable = np.zeros(N, bool)
    for i in range(N):
        rr = np.flatnonzero(item == i); same_wrong = (pB[rr] == pS[rr]) & (pB[rr] != g[rr]); sw_r0[i] = same_wrong[rot[rr] == 0][0]; sw_stable[i] = same_wrong.all()
    out = {"tag": tag, "rows": R, "B": {"acc_item": piB.mean() * 100, "acc_item_debiased": piBd.mean() * 100, "acc_sw_r0": piB[sw_r0].mean() * 100, "acc_sw_stable": piB[sw_stable].mean() * 100, "n_sw_r0": int(sw_r0.sum()), "n_sw_stable": int(sw_stable.sum())},
           "B_S_acc_item": per_item_mean((pS == g).astype(float), item).mean() * 100, "prior": prior[:4].round(4).tolist(), "variants": {}, "comparisons": {}}
    def evaluate(name, Z, base_pi=piB, base_pi_d=piBd, extra=None, base_name="B", cost=None, base_p=None):
        base_p = pB if base_p is None else base_p; okBase = (base_p == g).astype(float)
        p = pred(Z); ok = (p == g).astype(float); pi = per_item_mean(ok, item); pd_ = pred(debias(Z)); pid = per_item_mean((pd_ == g).astype(float), item)
        d, lo, hi = cluster_bootstrap_diff(base_pi, pi, clus_i, n_boot=NB, seed=CFG["seeds"]["bootstrap"]); p_ = cluster_signflip_p(base_pi, pi, clus_i, n_perm=NP, seed=CFG["seeds"]["randomisation"])[0]
        dd, dlo, dhi = cluster_bootstrap_diff(base_pi_d, pid, clus_i, n_boot=NB, seed=CFG["seeds"]["bootstrap"])
        sw_d, sw_lo, sw_hi = cluster_bootstrap_diff(base_pi[sw_r0], pi[sw_r0], clus_i[sw_r0], n_boot=NB); st_d, st_lo, st_hi = cluster_bootstrap_diff(base_pi[sw_stable], pi[sw_stable], clus_i[sw_stable], n_boot=NB)
        chg = p != base_p; rec = {"acc_item": pi.mean() * 100, "delta_vs_B": d * 100, "ci95": [lo * 100, hi * 100], "p_signflip": p_, "acc_item_debiased": pid.mean() * 100, "delta_debiased": dd * 100, "ci95_debiased": [dlo * 100, dhi * 100],
                              "acc_sw_r0": pi[sw_r0].mean() * 100, "delta_sw_r0": sw_d * 100, "ci95_sw_r0": [sw_lo * 100, sw_hi * 100], "acc_sw_stable": pi[sw_stable].mean() * 100, "delta_sw_stable": st_d * 100, "ci95_sw_stable": [st_lo * 100, st_hi * 100],
                              "acc_r0": ok[rot == 0].mean() * 100, "changed_rows": int(chg.sum()), "wrong_to_right": int((chg & (ok == 1)).sum()), "right_to_wrong": int((chg & (okBase == 1)).sum()), "by_task": {t: pi[task_i == t].mean() * 100 for t in ["sound", "music", "speech"]},
                              "letter_marginal_K4": (np.bincount(p[K == 4], minlength=4)[:4] / (K == 4).sum()).round(4).tolist(), "base": base_name}
        if cost: rec["cost"] = cost
        if extra: rec.update(extra)
        out["variants"][name] = rec; return pi
    def load_var(v):
        pth = os.path.join(ROOT, "cache", f"var_{tag}_{v}.npz"); return np.load(pth, allow_pickle=True) if os.path.exists(pth) else None
    def mk_cost(v, forwards=1, segs=1, note=""):
        m = man.get(f"{tag}/{v}", {}); return {"forwards": forwards, "audio_segments": segs, "ms_per_row": (1000 * m["mean_forward_sec"]) if m else None, "attn": m.get("attn"), "letter_rate": m.get("first_token_letter_rate"), "note": note}
    # ---- B_eager (same prompt, eager attention): noise reference
    BE = load_var("B_eager")
    if BE is not None:
        out["B_eager_vs_B_argmax_agree_pct"] = float((pred(BE["LOG"].astype(float)) == pB).mean() * 100); evaluate("B_eager", BE["LOG"].astype(float), cost=mk_cost("B_eager", note="eager attention; reference for MATA runs"))
    # ---- MATA
    for v in ["mata_main", "mata_a005", "mata_a02", "mata_lit"]:
        z = load_var(v)
        if z is not None: evaluate(v, z["LOG"].astype(float), cost=mk_cost(v, note="1 forward, eager attention"))
    z = load_var("mata_sil")
    if z is not None:
        piS = per_item_mean((pS == g).astype(float), item); evaluate("mata_sil", z["LOG"].astype(float), base_pi=piS, base_pi_d=per_item_mean((pred(debias(zS)) == g).astype(float), item), base_name="B_S", cost=mk_cost("mata_sil", note="silence input + MATA main; compare with B_S"), base_p=pS)
    # ---- AAD (offline)
    lB = ls(zB); lS = ls(zS)
    for a in [0.5, 1.0]: evaluate(f"aad_a{a}".replace(".", ""), np.where(np.isfinite(lB), (1 + a) * lB - a * lS, -np.inf), cost={"forwards": 2, "audio_segments": 2, "note": "offline from B and B_S (TFO-03); blank = zero waveform"})
    # ---- TCD (offline from B_eager + blur runs)
    if BE is not None:
        prep = json.load(open(os.path.join(ROOT, "results", f"prep_{tag}.json"))) if os.path.exists(os.path.join(ROOT, "results", f"prep_{tag}.json")) else None
        zE = BE["LOG"].astype(float); topk_id = BE["TOPK_ID"]; topk_lg = BE["TOPK_LG"].astype(float); RL = BE["RL"]
        lid = np.array(T1["head"]["letter_ids"]); r4 = RL[:, -H["L_attn"]:].mean(1)
        p5 = np.exp(topk_lg[:, :H["K_ent"]] - topk_lg[:, :H["K_ent"]].max(1, keepdims=True)); p5 /= p5.sum(1, keepdims=True); Hn = -(p5 * np.log(p5 + 1e-12)).sum(1) / np.log(H["K_ent"])
        gate = np.minimum(H["gamma_gate"] * r4 * Hn ** H["a"], 1.0)
        for v, lab in [("blur_S", "tcd_main"), ("blur_8", "tcd_W8"), ("blur_30", "tcd_W30")]:
            zb = load_var(v)
            if zb is None: continue
            zt = zb["LOG"].astype(float); tid = zb["TOPK_ID"]; lam = np.array([prep[str(i)]["lam"] for i in item]) if (prep and v == "blur_S") else np.full(R, H["lambda"][1])
            in_omega = np.zeros((R, 8), bool)
            for i in range(R):
                for k in range(K[i]): in_omega[i, k] = (lid[k] in topk_id[i, :H["K_orig"]]) or (lid[k] in tid[i, :H["K_blur"]])
            dpos = np.maximum(zE - zt, 0.0)
            ztcd = zE + (lam * gate)[:, None] * dpos * in_omega
            evaluate(lab, ztcd, extra={"gate_mean": float(gate.mean()), "gate_zero_frac": float((gate == 0).mean()), "lambda_mean": float(lam.mean()), "omega_letter_frac": float(in_omega[valid].mean()), "r_last4_mean": float(r4.mean()), "H_mean": float(Hn.mean())},
                     cost={"forwards": 2, "audio_segments": 2, "note": f"B_eager + {v}; gated positive-difference update on letters in Top16(z) U Top8(z_blur)"})
            if v == "blur_S":
                evaluate("tcd_nogate", zE + lam[:, None] * dpos * in_omega, cost={"forwards": 2, "note": "g = 1"}); evaluate("tcd_signed", zE + (lam * gate)[:, None] * (zE - zt) * in_omega, cost={"forwards": 2, "note": "signed difference"})
                evaluate("blur_only", zt, cost=mk_cost("blur_S", note="the slow-path view alone"))
    # ---- VTI-audio
    for v in ["vti_enc_a05_p075", "vti_enc_a02_p075", "vti_enc_a01_p075", "vti_enc_a10_p075", "vti_enc_a05_p050", "vti_proj_a05_p075", "vti_proj_a02_p075"]:
        z = load_var(v)
        if z is None: continue
        pth = os.path.join(ROOT, "cache", f"vti_dirs_{tag}_p{v.split('_p')[1]}.npz"); ci_ = set(np.load(pth)["calib_items"].tolist()) if os.path.exists(pth) else set()
        pi = evaluate(v, z["LOG"].astype(float), cost=mk_cost(v, note="1 forward + one-off calibration (50 clips x 20 masked copies)"))
        mask = np.array([i not in ci_ for i in range(N)]); out["variants"][v]["acc_item_excl_calib"] = pi[mask].mean() * 100; out["variants"][v]["delta_excl_calib"] = (pi[mask].mean() - piB[mask].mean()) * 100; out["variants"][v]["n_excl"] = int(mask.sum())
    # ---- crop
    prep = json.load(open(os.path.join(ROOT, "results", f"prep_{tag}.json"))) if os.path.exists(os.path.join(ROOT, "results", f"prep_{tag}.json")) else None
    for v in ["crop_C_rel", "crop_XC_rel", "crop_C_rand"]:
        z = load_var(v)
        if z is None: continue
        pi = evaluate(v, z["LOG"].astype(float), cost=mk_cost(v, forwards=1, segs=(2 if "XC" in v else 1)))
        if prep:
            whole = np.array([prep[str(i)]["crop_whole"] for i in range(N)]); out["variants"][v]["n_items_whole_clip"] = int(whole.sum()); out["variants"][v]["delta_cropped_items_only"] = (pi[~whole].mean() - piB[~whole].mean()) * 100
    # ---- sink
    z = load_var("sink_neutralize")
    if z is not None:
        st = [s for s in z["SINK"] if isinstance(s, dict)]; evaluate("sink_neutralize", z["LOG"].astype(float), extra={"rows_with_outliers_pct": float(np.mean([s["n_out"] > 0 for s in st]) * 100), "mean_outlier_tokens": float(np.mean([s["n_out"] for s in st])), "mean_audio_tokens": float(np.mean([s["n"] for s in st])), "llm_input_max_over_median_mean": float(np.mean([s["max"] / max(s["median"], 1e-6) for s in st]))}, cost=mk_cost("sink_neutralize"))
    for v in ["sink_enc_last", "sink_enc_all"]:  # post hoc: neutralisation inside the encoder
        z = load_var(v)
        if z is None: continue
        st = [s for s in z["SINK"] if isinstance(s, dict)]; fl = [s["first_layer_hit"] for s in st if s.get("first_layer_hit") is not None]
        evaluate(v, z["LOG"].astype(float), extra={"posthoc": True, "rows_with_outliers_pct": float(np.mean([s["n_out_total"] > 0 for s in st]) * 100), "mean_outlier_frames_last_layer": float(np.mean([s["n_out"] for s in st])), "mean_outlier_frames_total": float(np.mean([s["n_out_total"] for s in st])),
                                                   "mean_layers_hit": float(np.mean([s["layers_hit"] for s in st])), "first_layer_hit_median": (float(np.median(fl)) if fl else None), "mean_frames": float(np.mean([s["n"] for s in st]))}, cost=mk_cost(v))
    # ---- encoder sink diagnostic from the B_eager capture (per layer: max/median norm ratio, outlier frames, positions)
    if BE is not None and "ENC" in BE.files:
        ENC = BE["ENC"]; rr_ = BE["rows_r"]; rows0 = [i for i in range(len(ENC)) if rr_[i] == 0 and ENC[i] is not None]
        if rows0:
            Lenc = len(ENC[rows0[0]]); ratio = np.array([[e["max"] / max(e["median"], 1e-6) for e in ENC[i]] for i in rows0]); nout = np.array([[e["n_out5"] for e in ENC[i]] for i in rows0]); T = np.array([ENC[i][0]["T"] for i in rows0])
            layers = [{"layer": l, "max_over_median_mean": float(ratio[:, l].mean()), "rows_with_outliers_pct": float((nout[:, l] > 0).mean() * 100), "mean_n_out5": float(nout[:, l].mean())} for l in range(Lenc)]
            hit = [l for l in range(Lenc) if (nout[:, l] > 0).mean() > 0.5]; am = np.array([ENC[i][Lenc - 1]["argmax"] for i in rows0]); vals, cnt = np.unique(am % 100, return_counts=True); top = np.argsort(-cnt)[:5]
            out["enc_sink_diag"] = {"enc_layers": Lenc, "emergence_layer": (hit[0] if hit else None), "T_median": float(np.median(T)), "layers": layers, "argmax_mod100_top": [[int(vals[j]), int(cnt[j])] for j in top], "argmax_rel_pct_10_50_90": [float(x) for x in np.percentile(am / np.maximum(T, 1), [10, 50, 90])],
                                    "last_layer_max_over_median_mean": float(ratio[:, -1].mean()), "last_layer_rows_with_outliers_pct": float((nout[:, -1] > 0).mean() * 100), "last_layer_mean_n_out5": float(nout[:, -1].mean())}
    # ---- prompt-program vote (letters)
    progs = {"B": zB}
    for v in ["prompt_elim", "prompt_acoustic", "prompt_counterfactual", "prompt_P3"]:
        z = load_var(v)
        if z is not None: progs[v] = z["LOG"].astype(float); evaluate(v, progs[v], cost=mk_cost(v))
    if len(progs) >= 3:
        Ls = {k: ls(v) for k, v in progs.items()}; A = {k: pred(v) for k, v in progs.items()}; mean_ls = np.mean([Ls[k] for k in progs], axis=0); vote = np.zeros(R, int)
        for i in range(R):
            cnt = np.bincount([A[k][i] for k in progs], minlength=8)[:K[i]]; top = np.flatnonzero(cnt == cnt.max()); vote[i] = top[0] if len(top) == 1 else top[np.argmax(mean_ls[i, top])]
        Zv = np.full((R, 8), -np.inf); Zv[np.arange(R), vote] = 0.0
        evaluate(f"prompt_vote{len(progs)}", Zv, extra={"programs": list(progs)}, cost={"forwards": len(progs), "note": "majority over contents; ties -> mean log-softmax"}); evaluate(f"prompt_mean{len(progs)}", mean_ls, cost={"forwards": len(progs)})
        # oracle of the program pool (coverage only)
        anyok = np.any([A[k] == g for k in progs], axis=0); out["prompt_pool_oracle_item"] = per_item_mean(anyok, item).mean() * 100
    # ---- equal-budget bars from TFO-04
    try:
        s4 = json.load(open(os.path.join(TFO4, "results", f"score_{tag}.json")))
        out["bars_TFO04"] = {k: {"acc_item": s4["methods"][k]["acc_item"], "delta_vs_B": s4["comparisons"][f"{k}-B"]["delta_pp"], "ci95": s4["comparisons"][f"{k}-B"]["ci95"], "cost": s4["methods"][k]["cost"]} for k in ["perm3_B", "perm_agg_B", "cd_B", "debias_B", "pool_vote", "avg_BL"]}
    except Exception as e: out["bars_TFO04"] = {"error": str(e)}
    # ---- decision flags per method
    def flag(v, ctrl=None):
        r = out["variants"].get(v)
        if not r: return None
        bar = out.get("bars_TFO04", {}).get("perm3_B", {}).get("delta_vs_B")
        f = {"beats_B": r["ci95"][0] > 0, "beats_B_debiased": r["ci95_debiased"][0] > 0, "positive_on_silence_wrong": r["delta_sw_r0"] > 0, "not_dominated_by_perm3": (bar is None) or (r["delta_vs_B"] >= bar - 1e-9)}
        if ctrl and ctrl in out["variants"]: c = out["variants"][ctrl]; f["silence_control_delta"] = c["delta_vs_B"]; f["silence_control_shows_same_gain"] = c["delta_vs_B"] >= 0.5 * max(r["delta_vs_B"], 1e-9) and c["delta_vs_B"] > 0
        f["replicated_under_control"] = bool(f["beats_B"] and f["beats_B_debiased"] and f["positive_on_silence_wrong"] and f["not_dominated_by_perm3"] and not f.get("silence_control_shows_same_gain", False))
        return f
    out["decision"] = {"mata_main": flag("mata_main", "mata_sil"), "aad_a1": flag("aad_a10"), "tcd_main": flag("tcd_main"), "vti_main": flag("vti_enc_a05_p075"), "crop_XC_rel": flag("crop_XC_rel"), "sink_neutralize": flag("sink_neutralize"), "prompt_vote5": flag("prompt_vote5")}
    json.dump(out, open(os.path.join(ROOT, "results", f"score_{tag}.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"{tag}: B {out['B']['acc_item']:.2f} | " + " | ".join(f"{k} {v['acc_item']:.2f} ({v['delta_vs_B']:+.2f} [{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]; deb {v['delta_debiased']:+.2f}; sw {v['delta_sw_r0']:+.2f})" for k, v in out["variants"].items()))

def holm_all():
    keys = []; ps = []; MAINS = {"mata_main": "mata_main", "aad_a1": "aad_a10", "tcd_main": "tcd_main", "vti_main": "vti_enc_a05_p075", "crop_XC_rel": "crop_XC_rel", "sink_neutralize": "sink_neutralize", "prompt_vote5": "prompt_vote5"}
    for tag in CFG["models_run_order"]:
        p = os.path.join(ROOT, "results", f"score_{tag}.json")
        if not os.path.exists(p): continue
        s = json.load(open(p))
        for k, v in MAINS.items():
            if v in s["variants"]: keys.append(f"{tag}/{k}"); ps.append(s["variants"][v]["p_signflip"])
    if ps:
        adj = holm(ps); json.dump({k: {"p": p, "p_holm": a} for k, p, a in zip(keys, ps, adj)}, open(os.path.join(ROOT, "results", "holm.json"), "w"), indent=1); print("holm over", len(ps), "main comparisons")

if __name__ == "__main__":
    for tag in (sys.argv[1:] or CFG["models_run_order"]): main(tag)
    holm_all()
