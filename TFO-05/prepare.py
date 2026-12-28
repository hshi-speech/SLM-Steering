"""From B_eager (and G_eager): TCD stability S -> W_ms, lambda per item; attention-guided crop windows (relative saliency) and random windows. results/prep_<tag>.json"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo5.common import CFG, items, rows_for, ROOT, TOK_PER_SEC
tag = sys.argv[1]; suf = sys.argv[2] if len(sys.argv) > 2 else ""; fam = CFG["models"][tag]["family"]; H = CFG["methods"]["TCD"]["hyper"]
B = np.load(os.path.join(ROOT, "cache", f"var_{tag}_B_eager{suf}.npz"), allow_pickle=True); G = np.load(os.path.join(ROOT, "cache", f"var_{tag}_G_eager{suf}.npz"), allow_pickle=True)
rows = rows_for(); it = items(); r0 = {int(i): k for k, (i, r) in enumerate(zip(B["rows_item"], B["rows_r"])) if r == 0}; g0 = {int(i): k for k, i in enumerate(G["rows_item"])}
rng = np.random.default_rng(CFG["seeds"]["crop_rand"]); out = {}; tps = TOK_PER_SEC[fam]
for i in range(len(it)):
    if i not in r0: continue
    k = r0[i]; enc = B["ENC"][k]; rl = B["RL"][k]; Lenc = len(enc); Ldec = len(rl)
    M = np.array([e["M"] for e in enc]); F = np.array([e["F"] for e in enc]); S_l = M / (M + F + H["eps"])
    r_enc = rl[np.round(np.arange(Lenc) * (Ldec - 1) / max(Lenc - 1, 1)).astype(int)]; w = np.exp(H["tau"] * r_enc); w /= w.sum(); S = float((w * S_l).sum())
    W_ms = H["W_ms"][0] + (H["W_ms"][1] - H["W_ms"][0]) * S; lam = H["lambda"][0] + (H["lambda"][1] - H["lambda"][0]) * S
    sal_q = B["SAL"][k].astype(np.float64); sal_g = G["SAL"][g0[i]].astype(np.float64); n = min(len(sal_q), len(sal_g)); dur = it[i]["dur"]
    rel = (sal_q[:n] + 1e-6) / (sal_g[:n] + 1e-6); win = max(1, int(round(tps))); ker = np.ones(win) / win
    sm = np.convolve(rel, ker, mode="same"); peak = int(np.argmax(sm)); Wc = max(3.0, 0.3 * dur)
    if dur <= Wc: crop_rel = [0.0, dur]; whole = True
    else:
        c = peak / tps; a = min(max(0.0, c - Wc / 2), dur - Wc); crop_rel = [a, a + Wc]; whole = False
    a_r = 0.0 if dur <= Wc else float(rng.uniform(0, dur - Wc)); crop_rand = [a_r, min(dur, a_r + Wc)]
    out[str(i)] = {"S": S, "W_ms": W_ms, "lam": lam, "r_last4": float(np.mean(rl[-H["L_attn"]:])), "crop_rel": crop_rel, "crop_rand": crop_rand, "crop_whole": whole, "peak_s": peak / tps, "dur": dur, "sal_len": int(n)}
json.dump(out, open(os.path.join(ROOT, "results", f"prep_{tag}.json"), "w"), indent=1)
S = np.array([v["S"] for v in out.values()]); print(tag, "S mean/min/max", S.mean().round(3), S.min().round(3), S.max().round(3), "W_ms mean", np.mean([v["W_ms"] for v in out.values()]).round(1), "lam mean", np.mean([v["lam"] for v in out.values()]).round(2), "whole-clip crops", sum(v["crop_whole"] for v in out.values()))
