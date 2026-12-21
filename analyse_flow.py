"""Part 1 analysis: does the audio change reach the answer? Displacement (centred cosine distance) between conditions inside the audio span,
in the text span and at the last token, per layer and per error cell; attention mass on the audio span per cell; propagation ratio; by task."""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo2.common import CFG, items, ROOT, masked_argmax, cell_of, CELLS
sys.path.insert(0, os.path.join(ROOT, "..", "TFO-01"))
from tfo.stats import cluster_bootstrap_diff, cluster_bootstrap_mean

def cdist(X, Y, mu):
    """centred cosine distance per row: X, Y (N, L, d) or (N, d); mu broadcastable mean to subtract."""
    X = X.float() - mu; Y = Y.float() - mu
    cos = (X * Y).sum(-1) / (X.norm(dim=-1) * Y.norm(dim=-1) + 1e-6)
    return (1 - cos).numpy()

def main(tag):
    d = torch.load(os.path.join(ROOT, "cache", f"flow_{tag}.pt"), map_location="cpu", weights_only=False)
    S = d["S"]; it = d["items"]; N = d["N"]; L = S["audio"]["AUD"].shape[1]; pair = d["pairing"]
    K = np.array([m["K"] for m in it]); gold = np.array([m["gold_orig"] for m in it]); hashes = np.array([m["audio_hash"] for m in it]); tasks = np.array([m["task"] for m in it])
    pred = {c: np.array([masked_argmax(S[c]["LOG"][i].numpy(), K[i]) for i in range(N)]) for c in d["conds"]}
    cells = np.array([cell_of(pred["silence"][i] == gold[i], pred["audio"][i] == gold[i], pred["audio"][i] == pred["silence"][i]) for i in range(N)])
    changed_mm = pred["audio"] != pred["mismatch"]
    out = {"tag": tag, "model": d["model"], "N": N, "L": L, "acc_audio": float((pred["audio"] == gold).mean()), "acc_silence": float((pred["silence"] == gold).mean()), "acc_mismatch": float((pred["mismatch"] == gold).mean()),
           "cells": {c: int((cells == c).sum()) for c in CELLS}, "answer_changed_by_mismatch": float(changed_mm.mean())}
    lo, hi = int(np.ceil(0.5 * L)) - 1, int(np.floor(0.9 * L)) - 1   # TFO-01 window, 0-indexed inclusive
    win = slice(lo, hi + 1); out["window_layers_1idx"] = [lo + 1, hi + 1]
    # ---- displacements per layer
    disp = {}
    for pos in ["AUD", "TXT", "LAST"]:
        mu = S["audio"][pos].float().mean(0, keepdim=True)
        for other in ["mismatch", "silence"]:
            disp[f"{pos}_audio_vs_{other}"] = cdist(S["audio"][pos], S[other][pos], mu)
        # reference: real-audio last/text states of the item vs those of its donor (different clip AND different question)
        donor = np.array([p["donor"] for p in pair])
        disp[f"{pos}_item_vs_donor_real"] = cdist(S["audio"][pos], S["audio"][pos][donor], mu)
    for pos in ["EMB", "ENC"]:
        mu = S["audio"][pos].float().mean(0, keepdim=True)
        for other in ["mismatch", "silence"]: disp[f"{pos}_audio_vs_{other}"] = cdist(S["audio"][pos], S[other][pos], mu)
    # attention mass on the audio span (mean over heads) per layer
    att = {c: {"last": S[c]["ATT_LAST"].float().mean(-1).numpy(), "txt": S[c]["ATT_TXT"].float().mean(-1).numpy()} for c in d["conds"]}
    # ---- per-cell layer curves (means) and window scalars with cluster-bootstrap CIs
    curves = {}; scal = {}
    def ci(x, idx):
        m, l, h = cluster_bootstrap_mean(x[idx], hashes[idx], n_boot=4000); return [m, l, h]
    for key, D in disp.items():
        curves[key] = {}
        for c in CELLS + ["all"]:
            idx = np.arange(N) if c == "all" else np.flatnonzero(cells == c)
            if len(idx) == 0: continue
            curves[key][c] = D[idx].mean(0).tolist() if D.ndim == 2 else float(D[idx].mean())
            scal.setdefault(key, {})[c] = ci(D[:, win].mean(1) if D.ndim == 2 else D, idx)
    for c_ in d["conds"]:
        for q in ["last", "txt"]:
            key = f"att_{q}_{c_}"; curves[key] = {}
            for c in CELLS + ["all"]:
                idx = np.arange(N) if c == "all" else np.flatnonzero(cells == c)
                if len(idx) == 0: continue
                curves[key][c] = att[c_][q][idx].mean(0).tolist(); scal.setdefault(key, {})[c] = ci(att[c_][q][:, win].mean(1), idx)
    # propagation ratio in the window: LAST displacement / AUD displacement (audio vs mismatch), per item
    ratio = disp["LAST_audio_vs_mismatch"][:, win].mean(1) / (disp["AUD_audio_vs_mismatch"][:, win].mean(1) + 1e-6)
    ratio_txt = disp["TXT_audio_vs_mismatch"][:, win].mean(1) / (disp["AUD_audio_vs_mismatch"][:, win].mean(1) + 1e-6)
    scal["ratio_last_over_aud_mismatch"] = {c: ci(ratio, np.arange(N) if c == "all" else np.flatnonzero(cells == c)) for c in CELLS + ["all"] if c == "all" or (cells == c).any()}
    scal["ratio_txt_over_aud_mismatch"] = {c: ci(ratio_txt, np.arange(N) if c == "all" else np.flatnonzero(cells == c)) for c in CELLS + ["all"] if c == "all" or (cells == c).any()}
    # ---- paired contrasts: ignored vs audio_fixed (unpaired, cluster bootstrap over items of each group) for key scalars
    def contrast(x, A="ignored", B="audio_fixed"):
        ia, ib = np.flatnonzero(cells == A), np.flatnonzero(cells == B)
        if len(ia) < 5 or len(ib) < 5: return None
        rng = np.random.default_rng(0); boots = []
        ua, inva = np.unique(hashes[ia], return_inverse=True); ub, invb = np.unique(hashes[ib], return_inverse=True)
        sa = np.bincount(inva, weights=x[ia]); na = np.bincount(inva).astype(float); sb = np.bincount(invb, weights=x[ib]); nb = np.bincount(invb).astype(float)
        for _ in range(4000):
            ja = rng.integers(0, len(ua), len(ua)); jb = rng.integers(0, len(ub), len(ub)); boots.append(sa[ja].sum() / na[ja].sum() - sb[jb].sum() / nb[jb].sum())
        return {"diff": float(x[ia].mean() - x[ib].mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], "n": [len(ia), len(ib)]}
    out["contrast_ignored_minus_fixed"] = {
        "AUD_disp_mismatch_window": contrast(disp["AUD_audio_vs_mismatch"][:, win].mean(1)),
        "LAST_disp_mismatch_window": contrast(disp["LAST_audio_vs_mismatch"][:, win].mean(1)),
        "TXT_disp_mismatch_window": contrast(disp["TXT_audio_vs_mismatch"][:, win].mean(1)),
        "LAST_disp_silence_window": contrast(disp["LAST_audio_vs_silence"][:, win].mean(1)),
        "ENC_disp_mismatch": contrast(disp["ENC_audio_vs_mismatch"]), "EMB_disp_mismatch": contrast(disp["EMB_audio_vs_mismatch"]),
        "ratio_last_over_aud": contrast(ratio), "att_last_audio_window": contrast(att["audio"]["last"][:, win].mean(1)), "att_txt_audio_window": contrast(att["audio"]["txt"][:, win].mean(1)),
        "att_last_audio_minus_silence_window": contrast((att["audio"]["last"] - att["silence"]["last"])[:, win].mean(1))}
    # ---- does the final-position displacement predict that the answer changes under mismatch? (AUC)
    from sklearn.metrics import roc_auc_score
    out["auc_last_disp_predicts_answer_change_under_mismatch"] = float(roc_auc_score(changed_mm, disp["LAST_audio_vs_mismatch"][:, win].mean(1)))
    out["auc_att_last_predicts_answer_change_under_mismatch"] = float(roc_auc_score(changed_mm, att["audio"]["last"][:, win].mean(1)))
    out["auc_last_disp_predicts_correct"] = float(roc_auc_score(pred["audio"] == gold, disp["LAST_audio_vs_mismatch"][:, win].mean(1)))
    out["auc_att_last_predicts_correct"] = float(roc_auc_score(pred["audio"] == gold, att["audio"]["last"][:, win].mean(1)))
    # among ignored items: fraction whose last-token displacement is below the median of audio_fixed items ("audio never arrived")
    thr = np.median(disp["LAST_audio_vs_mismatch"][cells == "audio_fixed"][:, win].mean(1)) if (cells == "audio_fixed").any() else None
    if thr is not None:
        x = disp["LAST_audio_vs_mismatch"][:, win].mean(1)
        out["frac_below_fixed_median_last_disp"] = {c: float((x[cells == c] < thr).mean()) for c in CELLS if (cells == c).any()}
    # ---- non-circular control: restrict to items whose answer does NOT change under mismatch (displacement then cannot be driven by a decision flip)
    unch = ~changed_mm; out["mismatch_unchanged_control"] = {}
    for key in ["LAST_audio_vs_mismatch", "TXT_audio_vs_mismatch", "AUD_audio_vs_mismatch"]:
        x = disp[key][:, win].mean(1); out["mismatch_unchanged_control"][key] = {c: ci(x, np.flatnonzero((cells == c) & unch)) + [int(((cells == c) & unch).sum())] for c in CELLS if ((cells == c) & unch).sum() >= 5}
    out["mismatch_unchanged_control"]["contrast_ignored_minus_fixed_LAST"] = None
    ia, ib = np.flatnonzero((cells == "ignored") & unch), np.flatnonzero((cells == "audio_fixed") & unch)
    if len(ia) >= 5 and len(ib) >= 5:
        x = disp["LAST_audio_vs_mismatch"][:, win].mean(1); rng = np.random.default_rng(1); boots = []
        for _ in range(4000): boots.append(x[rng.choice(ia, len(ia))].mean() - x[rng.choice(ib, len(ib))].mean())
        out["mismatch_unchanged_control"]["contrast_ignored_minus_fixed_LAST"] = {"diff": float(x[ia].mean() - x[ib].mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], "n": [len(ia), len(ib)]}
    # early-layer displacement (first quarter of the network, before the decision forms) by cell
    q1 = slice(0, max(1, L // 4)); out["early_layers_1idx"] = [1, max(1, L // 4)]
    out["early_LAST_disp_mismatch_by_cell"] = {c: ci(disp["LAST_audio_vs_mismatch"][:, q1].mean(1), np.flatnonzero(cells == c)) for c in CELLS if (cells == c).any()}
    out["early_TXT_disp_mismatch_by_cell"] = {c: ci(disp["TXT_audio_vs_mismatch"][:, q1].mean(1), np.flatnonzero(cells == c)) for c in CELLS if (cells == c).any()}
    # ---- by task
    out["by_task"] = {}
    for t in ["sound", "music", "speech"]:
        m = tasks == t; out["by_task"][t] = {"n": int(m.sum()), "cells": {c: int(((cells == c) & m).sum()) for c in CELLS},
                                             "LAST_disp_mismatch_window_by_cell": {c: float(disp["LAST_audio_vs_mismatch"][(cells == c) & m][:, win].mean()) for c in CELLS if ((cells == c) & m).any()},
                                             "att_last_window_by_cell": {c: float(att["audio"]["last"][(cells == c) & m][:, win].mean()) for c in CELLS if ((cells == c) & m).any()}}
    out["curves"] = curves; out["window_scalars"] = scal
    out["cell_of_item"] = cells.tolist()
    json.dump(out, open(os.path.join(ROOT, "results", f"flow_{tag}.json"), "w"), indent=1)
    print(tag, "acc", round(out["acc_audio"], 3), "cells", out["cells"], "changed by mismatch", round(out["answer_changed_by_mismatch"], 3))
    for k, v in out["contrast_ignored_minus_fixed"].items(): print(f"  ignored-fixed {k}: {v}")
    for k in ["AUD_audio_vs_mismatch", "TXT_audio_vs_mismatch", "LAST_audio_vs_mismatch", "LAST_audio_vs_silence", "LAST_item_vs_donor_real", "att_last_audio", "att_last_silence", "ratio_last_over_aud_mismatch"]:
        print(f"  {k}: " + ", ".join(f"{c}={scal[k][c][0]:.3f}" for c in scal[k]))
    print("  AUC last-disp->changed", round(out["auc_last_disp_predicts_answer_change_under_mismatch"], 3), "att->changed", round(out["auc_att_last_predicts_answer_change_under_mismatch"], 3),
          "last-disp->correct", round(out["auc_last_disp_predicts_correct"], 3), "att->correct", round(out["auc_att_last_predicts_correct"], 3))
    mc = out["mismatch_unchanged_control"]; print("  mismatch-unchanged control LAST disp:", {c: round(v[0], 3) for c, v in mc["LAST_audio_vs_mismatch"].items()}, "ignored-fixed:", mc["contrast_ignored_minus_fixed_LAST"])
    print("  early layers", out["early_layers_1idx"], "LAST disp by cell:", {c: round(v[0], 3) for c, v in out["early_LAST_disp_mismatch_by_cell"].items()}, "TXT:", {c: round(v[0], 3) for c, v in out["early_TXT_disp_mismatch_by_cell"].items()})
    if "frac_below_fixed_median_last_disp" in out: print("  frac below fixed-median last disp:", {k: round(v, 3) for k, v in out["frac_below_fixed_median_last_disp"].items()})

if __name__ == "__main__":
    for tag in (sys.argv[1:] or list(CFG["models"])):
        if os.path.exists(os.path.join(ROOT, "cache", f"flow_{tag}.pt")): main(tag)
        else: print("missing cache for", tag)
