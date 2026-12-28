"""
Offline evaluation of intervene.py outputs (rotated MMAU, Qwen2-Audio).
For each config family (e.g. A/spec20, A/rand20_s0, B/dommean/L12): choose the strength (b or beta) by 5-fold CV
(same folds as head selection), report held-out accuracy, McNemar vs baseline, letter-calibrated accuracy, and a gated
variant that applies the intervention only when an out-of-fold correctness probe (final-position residual of the
unsteered pass) is below a CV-chosen threshold. Also flips by error type and per sub-category for the best family.
"""
import argparse, json, collections, re
import numpy as np, torch
from scipy.stats import binomtest
from probes import folds_for, cv_predict, masked_argmax

def mcnemar(a, b):
    n01 = int((a & ~b).sum()); n10 = int((~a & b).sum()); return n01, n10, (binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)

ap = argparse.ArgumentParser(); ap.add_argument("--interv", required=True); ap.add_argument("--cache", default="cache/mmau_q2a_instruct_rot.pt"); ap.add_argument("--out", required=True)
a = ap.parse_args(); dev = "cuda"
D = torch.load(a.interv, map_location="cpu", weights_only=False); meta = D["meta"]; N = len(meta); LOG = {k: v[:N].to(dev) for k, v in D["LOG"].items()}
gold = torch.tensor([m["gold"] for m in meta], device=dev); ncs = torch.tensor([m["n_choices"] for m in meta], device=dev); task = np.array([m["task"] for m in meta]); sub = np.array([m["sub"] for m in meta])
fold = np.array([m["fold"] for m in meta]); folds = [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(5)]
pred = lambda lg: masked_argmax(lg, ncs); base_p = pred(LOG["baseline"]); base_c = base_p == gold
C = torch.load(a.cache, map_location="cpu", weights_only=False)
assert [m["gold"] for m in C["meta"]][:N] == [m["gold"] for m in meta]
cache_c = (masked_argmax(C["LOG"]["audio"][:N].to(dev), ncs) == gold); print("baseline acc (this run / cache):", float(base_c.float().mean()), float(cache_c.float().mean()))
sil_p = masked_argmax(C["LOG"]["silence"][:N].to(dev), ncs)
# out-of-fold correctness probe score from the unsteered final-position residual (layer chosen = 25 as in the audit; fallback last)
H = C["H"]["audio"][:N].to(dev).float(); Lh = H.shape[1]; lay = min(24, Lh - 1)
yc = base_c.float()[:, None] * 2 - 1
from sklearn.metrics import roc_auc_score
P, _ = cv_predict(H[:, lay], yc, folds, lambda P, idx: roc_auc_score(base_c[idx].cpu().numpy(), P[:, 0].cpu().numpy()), strata=task)
conf = P[:, 0]; auc = roc_auc_score(base_c.cpu().numpy(), conf.cpu().numpy()); print(f"correctness probe AUC (OOF, layer {lay+1}): {auc:.3f}")
Y = torch.nn.functional.one_hot(gold.clamp_min(0), 8).float(); score = lambda P_, idx: float((masked_argmax(P_, ncs[idx]) == gold[idx]).float().mean())
def calib_acc(lg):
    P_, _ = cv_predict(lg, Y, folds, score, strata=task); return float((masked_argmax(P_, ncs) == gold).float().mean())
# group configs into families
fam = collections.defaultdict(list)
for cfg in D["configs"]:
    name = cfg["name"]; key = re.sub(r"/(b|beta)[0-9.]+$", "", name); fam[key].append((name, cfg.get("b", cfg.get("beta"))))
R = {"N": N, "baseline_acc": float(base_c.float().mean()), "calibrated_baseline": calib_acc(LOG["baseline"]), "probe_auc": auc, "families": {}}
print(f"calibrated baseline {R['calibrated_baseline']:.3f}")
THR = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]  # gate: intervene when probe score < thr (scores ~ in [-1, 1])
for key, members in fam.items():
    strengths = [s for _, s in members]; corr = {s: (pred(LOG[nm]) == gold) for nm, s in members}
    # CV over strength
    cv_pred = base_p.clone(); chosen = []
    for tr, te in folds:
        tr_t = torch.as_tensor(tr, device=dev); te_t = torch.as_tensor(te, device=dev)
        best = max(strengths, key=lambda s: float(corr[s][tr_t].float().mean())); chosen.append(best)
        cv_pred[te_t] = pred(LOG[[nm for nm, s in members if s == best][0]])[te_t]
    cv_c = cv_pred == gold; n01, n10, p = mcnemar(cv_c, base_c)
    # gated: choose (strength, thr) on train, apply on test
    g_pred = base_p.clone(); gch = []
    for tr, te in folds:
        tr_t = torch.as_tensor(tr, device=dev); te_t = torch.as_tensor(te, device=dev); bestv = (-1, None)
        for s in strengths:
            for th in THR:
                gp = torch.where(conf < th, pred(LOG[[nm for nm, s2 in members if s2 == s][0]]), base_p); v = float((gp[tr_t] == gold[tr_t]).float().mean())
                if v > bestv[0]: bestv = (v, (s, th))
        s, th = bestv[1]; gch.append((s, th)); g_pred[te_t] = torch.where(conf < th, pred(LOG[[nm for nm, s2 in members if s2 == s][0]]), base_p)[te_t]
    g_c = g_pred == gold; gn01, gn10, gp_ = mcnemar(g_c, base_c)
    # calibrated at the all-data best strength (optimistic for the intervention)
    best_all = max(strengths, key=lambda s: float(corr[s].float().mean())); cal = calib_acc(LOG[[nm for nm, s in members if s == best_all][0]])
    curve = {str(s): float(corr[s].float().mean()) for s in strengths}
    # flips by error type (CV prediction vs baseline), using silence prediction for the taxonomy
    fixed = cv_c & ~base_c; broken = ~cv_c & base_c
    tax = {"fixed_ignored": int((fixed & (base_p == sil_p)).sum()), "fixed_misheard_or_hurt": int((fixed & (base_p != sil_p)).sum()), "broken": int(broken.sum())}
    R["families"][key] = {"curve": curve, "cv_acc": float(cv_c.float().mean()), "chosen": chosen, "mcnemar": [n01, n10, p], "best_all_strength": best_all, "best_all_acc": float(corr[best_all].float().mean()),
                          "calibrated_best_all": cal, "gated_cv_acc": float(g_c.float().mean()), "gated_chosen": gch, "gated_mcnemar": [gn01, gn10, gp_], "gated_rate": float((conf < np.median([t for _, t in gch])).float().mean()), "flips": tax,
                          "by_task": {t: float(cv_c[torch.as_tensor(task == t, device=dev)].float().mean()) for t in ["speech", "sound", "music"]},
                          "by_sub": {s_: float(cv_c[torch.as_tensor(sub == s_, device=dev)].float().mean()) for s_ in sorted(set(sub))}}
    print(f"{key:28s} curve {' '.join(f'{s}:{v*100:.1f}' for s, v in curve.items())} | CV {cv_c.float().mean()*100:.1f} ({(cv_c.float().mean()-base_c.float().mean())*100:+.1f}, p={p:.3f}, +{n01}/-{n10}) | calib(best) {cal*100:.1f} ({(cal-R['calibrated_baseline'])*100:+.1f}) | gated CV {g_c.float().mean()*100:.1f} (p={gp_:.3f}) | flips {tax}", flush=True)
R["base_by_sub"] = {s_: float(base_c[torch.as_tensor(sub == s_, device=dev)].float().mean()) for s_ in sorted(set(sub))}
R["base_by_task"] = {t: float(base_c[torch.as_tensor(task == t, device=dev)].float().mean()) for t in ["speech", "sound", "music"]}
json.dump(R, open(a.out, "w")); print("saved", a.out)
