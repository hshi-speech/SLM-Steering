"""
Does any audio-silence steering gain survive letter-prior calibration?
For a cache: baseline letter logits; three steering variants evaluated at the final layer over a beta grid:
  last_layer      : h_final + beta * (h_final^aud - h_final^sil)
  specialist_raw  : paper method, K=20 heads selected on ALL data (favours steering), w_l = n_l/K, raw deltas
  specialist_nm   : same with norm-matched deltas
For every beta: raw accuracy (+McNemar vs baseline), calibrated accuracy = nested-CV 8-parameter ridge on the steered
letter logits (+McNemar vs calibrated baseline), predicted-A count. Paired bootstrap CI for the best-beta calibrated gain.
"""
import argparse, json, numpy as np, torch
from scipy.stats import binomtest
from probes import folds_for, cv_predict, masked_argmax

def rmsnorm(h, g, eps): return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * g
def mcnemar(a, b):
    n01 = int((a & ~b).sum()); n10 = int((~a & b).sum()); return n01, n10, (binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)

ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True); ap.add_argument("--head", default=None); ap.add_argument("--K", type=int, default=20)
a = ap.parse_args(); d = torch.load(a.cache, map_location="cpu", weights_only=False); meta = d["meta"]; dev = "cuda"; N = len(meta)
Ha = d["H"]["audio"].to(dev).float(); Hs = d["H"]["silence"].to(dev).float(); D = Ha - Hs; L = D.shape[1]
g = torch.tensor([m["gold"] for m in meta], device=dev); ncs = torch.tensor([m["n_choices"] for m in meta], device=dev); task = np.array([m["task"] for m in meta])
m8 = torch.arange(8, device=dev)[None] < ncs[:, None]
head = d["head"] if d.get("head") is not None else torch.load(a.head, map_location="cpu", weights_only=False)
W = head["W"].to(dev).float(); gw = head["g"].to(dev).float(); eps = float(head.get("eps", 1e-6))
hfin = Ha[:, -1]; base_lg = rmsnorm(hfin, gw, eps) @ W.T
pred = lambda lg: masked_argmax(lg, ncs); base_corr = pred(base_lg) == g
# specialist layer weights from ALL data (optimistic for steering)
att = d["ATT"].float().to(dev)  # (N, L, H)
c = base_corr.float(); ac = att - att.mean(0, keepdim=True); cc = c - c.mean()
rho = (ac * cc[:, None, None]).mean(0) / (ac.pow(2).mean(0).sqrt() * cc.pow(2).mean().sqrt() + 1e-8)
top = torch.topk(rho.abs().flatten(), a.K).indices; layers = (top // att.shape[2]); w = torch.bincount(layers, minlength=L).float() / a.K
norms = Ha.norm(dim=-1).mean(0); Dnm = D / norms.clamp_min(1e-3)[None, :, None] * norms[-1]
S = {"last_layer": D[:, -1], "specialist_raw": torch.einsum("nld,l->nd", D, w), "specialist_nm": torch.einsum("nld,l->nd", Dnm, w)}
betas = {"last_layer": [0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8], "specialist_raw": [0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32], "specialist_nm": [0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6]}
folds = folds_for(task, 5, seed=0); Y = torch.nn.functional.one_hot(g.clamp_min(0), 8).float()
score = lambda P, idx: float((masked_argmax(P, ncs[idx]) == g[idx]).float().mean())
def calib(lg):
    P, _ = cv_predict(lg, Y, folds, score, strata=task); return pred(P)
cal_base = calib(base_lg); cal_base_corr = cal_base == g
R = {"model": d.get("model"), "prompt": d.get("prompt", "P0"), "rotate": bool(d.get("rotate", False)), "N": N, "K": a.K,
     "specialist_layers": sorted(int(l) + 1 for l in torch.nonzero(w).flatten().tolist()),
     "baseline": {"acc": float(base_corr.float().mean()), "predA": int((pred(base_lg) == 0).sum()), "goldA": int((g == 0).sum()),
                  "acc_silence": float((pred(rmsnorm(Hs[:, -1], gw, eps) @ W.T) == g).float().mean()), "predA_silence": int((pred(rmsnorm(Hs[:, -1], gw, eps) @ W.T) == 0).sum()),
                  "calibrated_acc": float(cal_base_corr.float().mean())}, "steer": {}}
rng = np.random.default_rng(0)
for name, s in S.items():
    rows = []
    for b in betas[name]:
        lg = rmsnorm(hfin + b * s, gw, eps) @ W.T; p = pred(lg); corr = p == g
        n01, n10, pv = mcnemar(corr, base_corr); cp = calib(lg); ccorr = cp == g; c01, c10, cpv = mcnemar(ccorr, cal_base_corr)
        rows.append({"beta": b, "acc": float(corr.float().mean()), "predA": int((p == 0).sum()), "mcnemar_p": pv, "new_only": n01, "base_only": n10,
                     "calibrated_acc": float(ccorr.float().mean()), "calibrated_mcnemar_p": cpv, "cal_new_only": c01, "cal_base_only": c10, "flipped": int((p != pred(base_lg)).sum())})
        rows[-1]["_ccorr"] = ccorr.cpu().numpy()
    best = max(rows, key=lambda r: r["calibrated_acc"]); diff = best["_ccorr"].astype(float) - cal_base_corr.cpu().numpy().astype(float)
    boots = [diff[rng.integers(0, N, N)].mean() for _ in range(2000)]
    for r in rows: r.pop("_ccorr")
    R["steer"][name] = {"rows": rows, "best_raw": max(rows, key=lambda r: r["acc"]), "best_calibrated": {**best, "gain_vs_calibrated_baseline": best["calibrated_acc"] - R["baseline"]["calibrated_acc"], "boot95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}}
    print(f"[{name}] layers={R['specialist_layers'] if name != 'last_layer' else [L]} base {R['baseline']['acc']*100:.1f} (calib {R['baseline']['calibrated_acc']*100:.1f}) | best raw β={R['steer'][name]['best_raw']['beta']} {R['steer'][name]['best_raw']['acc']*100:.1f} p={R['steer'][name]['best_raw']['mcnemar_p']:.3f} predA {R['baseline']['predA']}→{R['steer'][name]['best_raw']['predA']} | best calibrated β={best['beta']} {best['calibrated_acc']*100:.1f} (Δ={R['steer'][name]['best_calibrated']['gain_vs_calibrated_baseline']*100:+.1f}, 95% CI {R['steer'][name]['best_calibrated']['boot95'][0]*100:+.1f}..{R['steer'][name]['best_calibrated']['boot95'][1]*100:+.1f}, p={best['calibrated_mcnemar_p']:.3f})", flush=True)
json.dump(R, open(a.out, "w")); print("saved", a.out)
