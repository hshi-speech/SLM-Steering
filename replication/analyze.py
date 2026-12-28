"""
Offline analysis of cached Qwen2.5-Omni final-position states on MMAU test-mini.
All hyper-parameters (alpha, beta, layer, head set) are selected with 5-fold CV:
chosen on 4 folds, evaluated on the held-out fold; 'oracle' = best single setting on all data (optimistic).
"""
import argparse, json, math, random
import numpy as np
import torch
from scipy.stats import binomtest, mannwhitneyu
from sklearn.metrics import roc_auc_score
from headlm import load_head, letter_logits

torch.set_grad_enabled(False)


def mcnemar(c_base, c_new):
    b = int((c_base & ~c_new).sum()); c = int((~c_base & c_new).sum())
    if b + c == 0:
        return 1.0, b, c
    return binomtest(min(b, c), b + c, 0.5).pvalue, b, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/home/zixiongsu/steering/cache/mmau_qwen25omni.pt")
    ap.add_argument("--out", default="/home/zixiongsu/steering/results/analysis.json")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rand_seeds", type=int, default=20)
    args = ap.parse_args()

    d = torch.load(args.cache)
    meta, H, LOG, ATT, conds = d["meta"], d["H"], d["LOG"], d["ATT"], d["conds"]
    N = len(meta); nL = H["audio"].shape[1]; nH = ATT.shape[2] if ATT is not None else 0
    gold = torch.tensor([m["gold"] for m in meta]); nc = torch.tensor([m["n_choices"] for m in meta])
    task = np.array([m["task"] for m in meta]); sub = np.array([m["sub"] for m in meta])
    mask = torch.arange(8)[None] < nc[:, None]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if d.get("head") is not None:
        head = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in d["head"].items()}
    else:
        head = load_head(dev); head["eps"] = 1e-6
    print("model:", d.get("model", "Qwen/Qwen2.5-Omni-7B"), "layers:", nL, "heads:", nH, "eps:", head["eps"])
    mask_dev = mask.to(dev)
    refs = [c for c in conds if c != "audio"]
    R = {"N": N, "conds": conds}
    PER = {}  # per-example CV correctness for key methods (for sub-category breakdowns)

    def predict(logits):
        logits = logits.to(dev)
        return logits.masked_fill(~mask_dev, -1e9).argmax(-1).cpu()

    def correct(logits):
        return predict(logits) == gold

    # ---------- folds: stratified by task ----------
    rng = np.random.default_rng(args.seed)
    fold = np.zeros(N, dtype=int)
    for t in np.unique(task):
        idx = np.where(task == t)[0]; rng.shuffle(idx)
        for k, i in enumerate(idx):
            fold[i] = k % args.folds
    fold = torch.tensor(fold)

    def cv(correct_grid, names):
        """correct_grid: (G, N) bool. Pick best grid point on train folds, evaluate on test fold."""
        acc_tr = []
        test_correct = torch.zeros(N, dtype=torch.bool); chosen = []
        for f in range(args.folds):
            tr = fold != f; te = fold == f
            g = int(correct_grid[:, tr].float().mean(1).argmax())
            chosen.append(names[g]); test_correct[te] = correct_grid[g][te]
        oracle_g = int(correct_grid.float().mean(1).argmax())
        return {"cv_acc": test_correct.float().mean().item(), "chosen_per_fold": chosen,
                "oracle_acc": correct_grid[oracle_g].float().mean().item(), "oracle_setting": names[oracle_g]}, test_correct

    def by_task(c):
        return {t: round(c[torch.tensor(task == t)].float().mean().item() * 100, 2) for t in ["speech", "sound", "music"]}

    # ---------- baselines ----------
    base_c = correct(LOG["audio"]); base_pred = predict(LOG["audio"])
    R["baseline"] = {"acc": base_c.float().mean().item(), "by_task": by_task(base_c)}
    for r in refs:
        c = correct(LOG[r]); R[f"{r}_only"] = {"acc": c.float().mean().item(), "by_task": by_task(c)}
    # flip diagnostics
    for r in refs:
        flip = predict(LOG[r]) != base_pred
        R[f"flip_vs_{r}"] = {"flip_rate": flip.float().mean().item(),
                              "acc_flipped": base_c[flip].float().mean().item() if flip.any() else None,
                              "acc_unflipped": base_c[~flip].float().mean().item()}
    # gold position prior & letter bias
    R["gold_pos_dist"] = torch.bincount(gold, minlength=8).tolist()
    R["pred_pos_dist_audio"] = torch.bincount(base_pred, minlength=8).tolist()
    for r in refs:
        R[f"pred_pos_dist_{r}"] = torch.bincount(predict(LOG[r]), minlength=8).tolist()
    print(f"N={N}  baseline acc={R['baseline']['acc']*100:.2f}  by task={R['baseline']['by_task']}")
    for r in refs:
        print(f"  {r}-only acc={R[f'{r}_only']['acc']*100:.2f}  flip-rate={R[f'flip_vs_{r}']['flip_rate']*100:.1f}%  acc(flipped)={R[f'flip_vs_{r}']['acc_flipped']*100:.1f} acc(unflipped)={R[f'flip_vs_{r}']['acc_unflipped']*100:.1f}")

    # ---------- logit-level contrastive decoding ----------
    alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0]
    R["contrastive_decoding"] = {}
    for r in refs:
        grid = torch.stack([correct(LOG["audio"] - a * LOG[r]) for a in alphas])
        res, tc = cv(grid, [f"alpha={a}" for a in alphas])
        p, b, c = mcnemar(base_c, tc); res.update({"mcnemar_p": p, "base_only_correct": b, "new_only_correct": c, "by_task": by_task(tc)})
        res["curve"] = {f"{a}": round(grid[i].float().mean().item() * 100, 2) for i, a in enumerate(alphas)}
        R["contrastive_decoding"][r] = res
        PER[f"CD/{r}"] = tc.tolist()
        print(f"[CD ref={r}] cv={res['cv_acc']*100:.2f} oracle={res['oracle_acc']*100:.2f} ({res['oracle_setting']}) p={p:.3g} by_task={res['by_task']}")

    # ---------- residual steering at final layer ----------
    Hf = H["audio"].to(dev).float()             # (N, L, d)
    hfin = Hf[:, -1]                            # (N, d)
    norm_final = hfin.norm(dim=-1, keepdim=True)
    layer_norms = Hf.norm(dim=-1)               # (N, L)
    R["mean_resid_norm_per_layer"] = [round(x, 1) for x in layer_norms.mean(0).tolist()]
    D = {r: Hf - H[r].to(dev).float() for r in refs}    # (N, L, d)
    Dnm = {r: D[r] / layer_norms.unsqueeze(-1).clamp_min(1e-3) * norm_final.unsqueeze(1) for r in refs}
    R["mean_delta_norm_per_layer"] = {r: [round(x, 1) for x in D[r].norm(dim=-1).mean(0).tolist()] for r in refs}

    def steer_correct(r, w, betas, norm_match):
        Dr = Dnm[r] if norm_match else D[r]
        w = w.to(dev)
        s = torch.einsum("nld,l->nd", Dr, w)
        return torch.stack([correct(letter_logits(hfin + b * s, head)) for b in betas])

    betas_raw = [0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    betas_nm = [0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6]
    R["steering"] = {}
    for nm in [False, True]:
        betas = betas_nm if nm else betas_raw
        tag = "normmatch" if nm else "raw"
        for r in refs:
            # single layer (joint selection of layer and beta)
            grid, names = [], []
            per_layer_oracle = {}
            for l in range(nL):
                w = torch.zeros(nL); w[l] = 1.0
                cs = list(steer_correct(r, w, betas, nm))
                grid += cs; names += [f"layer={l+1},beta={b}" for b in betas]
                per_layer_oracle[l + 1] = round(max(c.float().mean().item() for c in cs) * 100, 2)
            res, tc = cv(torch.stack(grid), names)
            p, b_, c_ = mcnemar(base_c, tc); res.update({"mcnemar_p": p, "by_task": by_task(tc), "per_layer_oracle": per_layer_oracle})
            R["steering"][f"single_layer/{tag}/{r}"] = res
            PER[f"single_layer/{tag}/{r}"] = tc.tolist()
            print(f"[single-layer {tag} ref={r}] cv={res['cv_acc']*100:.2f} oracle={res['oracle_acc']*100:.2f} ({res['oracle_setting']}) p={p:.3g} by_task={res['by_task']}")
            # fixed layer sets
            q = nL // 4; m0, m1 = int(nL * 0.35), int(nL * 0.65)
            w_lastq = torch.zeros(nL); w_lastq[-q:] = 1.0 / q
            w_mid = torch.zeros(nL); w_mid[m0:m1] = 1.0 / (m1 - m0)
            for setname, w in [("last_layer", torch.eye(nL)[-1]), ("all_uniform", torch.ones(nL) / nL),
                               ("last_quarter_uniform", w_lastq), ("mid_third_uniform", w_mid)]:
                grid = steer_correct(r, w, betas, nm)
                res, tc = cv(grid, [f"beta={b}" for b in betas])
                p, b_, c_ = mcnemar(base_c, tc); res.update({"mcnemar_p": p, "by_task": by_task(tc)})
                res["curve"] = {f"{b}": round(grid[i].float().mean().item() * 100, 2) for i, b in enumerate(betas)}
                R["steering"][f"{setname}/{tag}/{r}"] = res
                PER[f"{setname}/{tag}/{r}"] = tc.tolist()
                print(f"[{setname} {tag} ref={r}] cv={res['cv_acc']*100:.2f} oracle={res['oracle_acc']*100:.2f} ({res['oracle_setting']}) p={p:.3g}")

    # ---------- specialist heads ----------
    if ATT is not None:
        A = ATT.float()  # (N, L, H)
        y = base_c.float()

        def head_rho(idx):
            a = A[idx]; yy = y[idx]
            a = a - a.mean(0); yy = yy - yy.mean()
            den = a.pow(2).sum(0).sqrt() * yy.pow(2).sum().sqrt()
            return (a * yy[:, None, None]).sum(0) / den.clamp_min(1e-8)   # (L, H)

        def heads_to_w(heads):
            w = torch.zeros(nL)
            for (l, h) in heads: w[l] += 1.0
            return w / w.sum()

        # descriptive: rho on all data
        rho_all = head_rho(torch.ones(N, dtype=torch.bool))
        flat = rho_all.flatten(); top = flat.abs().topk(30).indices
        R["specialist_heads_all_data_top30"] = [{"layer": int(i // nH) + 1, "head": int(i % nH), "rho": round(flat[i].item(), 3),
                                                  "mean_audio_attn": round(A[:, i // nH, i % nH].mean().item(), 3)} for i in top]
        print("top-10 heads by |rho| (all data):", [(h["layer"], h["head"], h["rho"]) for h in R["specialist_heads_all_data_top30"][:10]])

        R["specialist"] = {}
        for K in [10, 20, 30]:
            # listening score AUC + flip test (per fold, heads chosen on train)
            Aspec = torch.zeros(N)
            for f in range(args.folds):
                tr = fold != f; te = fold == f
                rho = head_rho(tr); flat = rho.flatten(); top = flat.abs().topk(K).indices
                sel_rho = flat[top]; a_te = A[te].flatten(1)[:, top]
                Aspec[te] = (a_te * sel_rho[None]).sum(1) / sel_rho.abs().sum()
            auc = roc_auc_score(base_c.numpy(), Aspec.numpy())
            flip = predict(LOG["silence"]) != base_pred if "silence" in LOG else None
            fl = {}
            if flip is not None and flip.any():
                u = mannwhitneyu(Aspec[flip].numpy(), Aspec[~flip].numpy(), alternative="greater")
                fl = {"Aspec_flipped": Aspec[flip].mean().item(), "Aspec_unflipped": Aspec[~flip].mean().item(), "mw_p": u.pvalue}
            # random-head AUC control
            rand_auc = []
            for s in range(args.rand_seeds):
                g = torch.Generator().manual_seed(s); top = torch.randperm(nL * nH, generator=g)[:K]
                Ar = torch.zeros(N)
                for f in range(args.folds):
                    tr = fold != f; te = fold == f
                    rho = head_rho(tr).flatten()[top]
                    Ar[te] = (A[te].flatten(1)[:, top] * rho[None]).sum(1) / rho.abs().sum().clamp_min(1e-8)
                rand_auc.append(roc_auc_score(base_c.numpy(), Ar.numpy()))
            R["specialist"][f"K={K}/listening"] = {"auc": auc, "random_auc_mean": float(np.mean(rand_auc)), "random_auc_std": float(np.std(rand_auc)), **fl}
            print(f"[listening K={K}] AUC={auc:.3f} random={np.mean(rand_auc):.3f}±{np.std(rand_auc):.3f} " + (f"Aspec flipped={fl['Aspec_flipped']:.3f} vs {fl['Aspec_unflipped']:.3f} p={fl['mw_p']:.3g}" if fl else ""))

            # specialist-guided layer steering (heads + beta chosen on train folds)
            for nm in [False, True]:
                betas = betas_nm if nm else betas_raw; tag = "normmatch" if nm else "raw"
                for r in refs:
                    tc = torch.zeros(N, dtype=torch.bool); chosen = []
                    for f in range(args.folds):
                        tr = fold != f; te = fold == f
                        rho = head_rho(tr); flat = rho.flatten(); top = flat.abs().topk(K).indices
                        heads = [(int(i // nH), int(i % nH)) for i in top]; w = heads_to_w(heads)
                        cs = steer_correct(r, w, betas, nm)
                        g = int(cs[:, tr].float().mean(1).argmax()); tc[te] = cs[g][te]
                        chosen.append({"beta": betas[g], "layers": sorted(int(l) + 1 for l in torch.nonzero(w).flatten().tolist())})
                    p, b_, c_ = mcnemar(base_c, tc)
                    res = {"cv_acc": tc.float().mean().item(), "mcnemar_p": p, "by_task": by_task(tc), "chosen_per_fold": chosen}
                    # random-head control (same procedure)
                    rand = []
                    for s in range(args.rand_seeds):
                        g_ = torch.Generator().manual_seed(1000 + s); top = torch.randperm(nL * nH, generator=g_)[:K]
                        heads = [(int(i // nH), int(i % nH)) for i in top]; w = heads_to_w(heads)
                        cs = steer_correct(r, w, betas, nm)
                        tcr = torch.zeros(N, dtype=torch.bool)
                        for f in range(args.folds):
                            tr = fold != f; te = fold == f
                            gg = int(cs[:, tr].float().mean(1).argmax()); tcr[te] = cs[gg][te]
                        rand.append(tcr.float().mean().item())
                    res.update({"random_cv_mean": float(np.mean(rand)), "random_cv_std": float(np.std(rand))})
                    R["specialist"][f"K={K}/steer/{tag}/{r}"] = res
                    PER[f"K={K}/steer/{tag}/{r}"] = tc.tolist()
                    if K == 20:  # descriptive beta curve with heads chosen on all data
                        flat = rho_all.flatten(); top = flat.abs().topk(K).indices
                        w_all = heads_to_w([(int(i // nH), int(i % nH)) for i in top])
                        cs_all = steer_correct(r, w_all, betas, nm)
                        res["curve_all_data"] = {f"{b}": round(cs_all[i].float().mean().item() * 100, 2) for i, b in enumerate(betas)}
                        res["layers_all_data"] = sorted(int(l) + 1 for l in torch.nonzero(w_all).flatten().tolist())
                    print(f"[specialist K={K} {tag} ref={r}] cv={res['cv_acc']*100:.2f} p={p:.3g} random={np.mean(rand)*100:.2f}±{np.std(rand)*100:.2f} by_task={res['by_task']} layers(fold0)={chosen[0]['layers']} beta(fold0)={chosen[0]['beta']}")

    PER["baseline"] = base_c.tolist()
    R["per_example"] = PER
    R["meta_sub"] = sub.tolist(); R["meta_task"] = task.tolist()
    json.dump(R, open(args.out, "w"), indent=1, default=float)
    print("saved", args.out)


if __name__ == "__main__":
    main()
