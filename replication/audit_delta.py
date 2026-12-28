"""What is in the audio−silence delta at the final position? Per layer: fraction of delta variance explained by
(a) task domain, (b) source dataset identity, (c) log-duration, (d) gold letter, (e) the predicted-letter change; plus
the letter-distribution effect of last-layer steering (does steering mainly re-weight the option-position prior?)."""
import argparse, json, numpy as np, torch
def rmsnorm(h, g, eps): return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * g
def r2_cat(D, labels):
    classes = sorted(set(labels)); lab = np.array(labels); tot = D.var(0, unbiased=False).sum()
    mu = D.mean(0); between = sum((lab == c).sum() * (D[torch.as_tensor(lab == c, device=D.device)].mean(0) - mu).pow(2).sum() for c in classes) / D.shape[0]
    return float(between / tot)
def r2_lin(D, x):
    x = torch.as_tensor(x, device=D.device, dtype=torch.float32); x = (x - x.mean()) / x.std(); Dc = D - D.mean(0)
    beta = (Dc * x[:, None]).mean(0); return float((beta[None] * x[:, None]).pow(2).mean(0).sum() / Dc.pow(2).mean(0).sum())
ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True); ap.add_argument("--head", default=None)
a = ap.parse_args(); d = torch.load(a.cache, map_location="cpu", weights_only=False); meta = d["meta"]; dev = "cuda"
Ha = d["H"]["audio"].to(dev).float(); Hs = d["H"]["silence"].to(dev).float(); D = Ha - Hs; L = D.shape[1]
task = [m["task"] for m in meta]; dset = [m["dataset"] for m in meta]; dur = np.log([m["dur"] for m in meta]); gold = [m["gold"] for m in meta]
ncs = torch.tensor([m["n_choices"] for m in meta], device=dev); g = torch.tensor(gold, device=dev)
LOG = {c: d["LOG"][c].to(dev) for c in d["LOG"]}; m8 = torch.arange(8, device=dev)[None] < ncs[:, None]
pa = LOG["audio"].masked_fill(~m8, -1e9).argmax(1); ps = LOG["silence"].masked_fill(~m8, -1e9).argmax(1)
R = {"model": d.get("model"), "r2": {k: [] for k in ["task", "dataset", "dataset_within_task", "logdur", "gold", "pred_audio", "pred_change"]}, "cos_to_mean": [], "pc1_frac": []}
for l in range(L):
    Dl = D[:, l]
    R["r2"]["task"].append(r2_cat(Dl, task)); R["r2"]["dataset"].append(r2_cat(Dl, dset))
    R["r2"]["dataset_within_task"].append(r2_cat(Dl, [t + "/" + s for t, s in zip(task, dset)]))
    R["r2"]["logdur"].append(r2_lin(Dl, dur)); R["r2"]["gold"].append(r2_cat(Dl, gold)); R["r2"]["pred_audio"].append(r2_cat(Dl, pa.tolist()))
    R["r2"]["pred_change"].append(r2_cat(Dl, [f"{int(x)}>{int(y)}" for x, y in zip(ps, pa)]))
    mu = Dl.mean(0); R["cos_to_mean"].append(float(torch.nn.functional.cosine_similarity(Dl, mu[None], dim=-1).mean()))
    Dc = Dl - mu; s = torch.linalg.svdvals(Dc); R["pc1_frac"].append(float(s[0] ** 2 / (s ** 2).sum()))
for k, v in R["r2"].items(): print(f"R2 {k:22s}", [round(x, 3) for x in v])
print("mean cos(delta_i, mean delta):", [round(x, 2) for x in R["cos_to_mean"]]); print("PC1 variance fraction:", [round(x, 2) for x in R["pc1_frac"]])
# steering and the letter prior
head = d["head"] if d.get("head") is not None else torch.load(a.head, map_location="cpu", weights_only=False)
W = head["W"].to(dev).float(); gw = head["g"].to(dev).float(); eps = float(head.get("eps", 1e-6))
R["letter_dist"] = {"gold": torch.bincount(g.clamp_min(0), minlength=8).tolist(), "pred_audio": torch.bincount(pa, minlength=8).tolist(), "pred_silence": torch.bincount(ps, minlength=8).tolist()}
R["steer_last_layer"] = {}
for beta in [0.5, 1, 2, 3, 4, 8]:
    h = Ha[:, -1] + beta * D[:, -1]; lg = rmsnorm(h, gw, eps) @ W.T; p = lg.masked_fill(~m8, -1e9).argmax(1)
    R["steer_last_layer"][str(beta)] = {"acc": float((p == g).float().mean()), "pred_dist": torch.bincount(p, minlength=8).tolist(), "flipped": int((p != pa).sum())}
# a pure letter-bias intervention for comparison: add a constant bias vector b to letter logits, fit by CV? here: oracle per-letter bias grid on A only
best = None
for bA in np.arange(0, 4.01, 0.25):
    lg = LOG["audio"].clone(); lg[:, 0] += bA; p = lg.masked_fill(~m8, -1e9).argmax(1); acc = float((p == g).float().mean())
    if best is None or acc > best[1]: best = (float(bA), acc, torch.bincount(p, minlength=8).tolist())
R["oracle_A_bias"] = {"bias": best[0], "acc": best[1], "pred_dist": best[2]}
# does the steering gain survive letter-prior calibration? CV ridge on the 8 letter logits (same folds as the probes)
from probes import folds_for, cv_predict, masked_argmax
folds = folds_for(np.array(task), 5, seed=0); Y = torch.nn.functional.one_hot(g.clamp_min(0), 8).float()
score = lambda P, idx: float((masked_argmax(P, ncs[idx]) == g[idx]).float().mean())
def calib_acc(lg):
    P, _ = cv_predict(lg, Y, folds, score, strata=np.array(task)); return float((masked_argmax(P, ncs) == g).float().mean())
R["calibrated"] = {"baseline": calib_acc(LOG["audio"])}
for beta in [0.5, 1, 2, 3, 4, 8]:
    h = Ha[:, -1] + beta * D[:, -1]; lg = rmsnorm(h, gw, eps) @ W.T; R["calibrated"][f"steer_last_beta{beta}"] = calib_acc(lg)
print("calibrated (CV letter-bias) accuracies:", {k: round(v, 3) for k, v in R["calibrated"].items()})
print("letter dist:", R["letter_dist"]); print("steer last layer:", json.dumps(R["steer_last_layer"])); print("oracle A-bias:", R["oracle_A_bias"])
json.dump(R, open(a.out, "w"))
