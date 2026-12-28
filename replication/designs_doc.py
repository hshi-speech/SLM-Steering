"""Assemble results/DESIGNS.md from eval_interv_A.json, eval_interv_B.json, eval_cd.json."""
import json, os
J = lambda p: json.load(open(p)) if os.path.exists(p) else None
A, B, C = J("results/eval_interv_A.json"), J("results/eval_interv_B.json"), J("results/eval_cd.json")
pct = lambda x: f"{100*x:.1f}"; pp = lambda x: f"{100*x:+.1f}"
out = ["# Three steering designs after the audit — Qwen2-Audio-7B-Instruct, MMAU test-mini", "",
"Protocol for A and B: option order rotated so the gold letter is uniform (removes the position prior); letter-logit scoring; strength",
"(attention bias b or in-span β) chosen by 5-fold CV; specialist heads selected on the training folds; McNemar vs the unsteered baseline;",
"'calibrated' = 8-parameter letter-logit calibration (nested CV) applied to both; 'gated' = intervene only when an out-of-fold correctness",
"probe on the unsteered final-position residual is below a CV-chosen threshold.", ""]
def fam_table(E, title, order):
    rows = ["| family | strength curve (acc %) | CV acc | Δ vs baseline | McNemar (+/−, p) | calibrated (best strength) Δ | gated CV acc (p) | flips: fixed-ignored / fixed-other / broken |", "|---|---|---|---|---|---|---|---|"]
    fams = E["families"]; keys = [k for k in order if k in fams] + [k for k in fams if k not in order]
    for k in keys:
        f = fams[k]; cur = " ".join(f"{s}:{v*100:.1f}" for s, v in f["curve"].items()); n01, n10, p = f["mcnemar"]; gp = f["gated_mcnemar"][2]; fl = f["flips"]
        rows.append(f"| {k} | {cur} | {pct(f['cv_acc'])} | {pp(f['cv_acc']-E['baseline_acc'])} | +{n01}/−{n10}, p={p:.3f} | {pp(f['calibrated_best_all']-E['calibrated_baseline'])} | {pct(f['gated_cv_acc'])} (p={gp:.3f}) | {fl['fixed_ignored']} / {fl['fixed_misheard_or_hurt']} / {fl['broken']} |")
    return [f"## {title}", "", f"Baseline (rotated) {pct(E['baseline_acc'])}; calibrated baseline {pct(E['calibrated_baseline'])}; correctness-probe AUC {E['probe_auc']:.2f}.", ""] + rows + [""]
if A: out += fam_table(A, "Design A: attention amplification toward the audio span", ["A/spec20", "A/rand20_s0", "A/rand20_s1", "A/rand20_s2", "A/speclayers_allheads", "A/allheads"])
if B: out += fam_table(B, "Design B: in-span token-level steering at a middle layer (continued forward pass)", sorted(B["families"]))
if C:
    P = [v for k, v in C.items() if "pope" in k]; G = [v for k, v in C.items() if "gen" in k]
    if P:
        P = P[0]; out += ["## Design C1: audio-POPE (yes/no presence questions from MMAU sound/music options)", "",
        "| decision rule | acc | F1 | yes-rate on distractors (hallucination) | yes-rate on gold (recall) |", "|---|---|---|---|---|"]
        for k, lab in [("baseline_thr0", "audio margin > 0"), ("silence_thr0", "silence margin > 0 (text prior only)"), ("calibrated_baseline_cv", "audio margin > τ (CV)"), ("cd_cv", "CD: audio − α·silence > τ (CV)")]:
            m = P[k]; out.append(f"| {lab} | {pct(m['acc'])} | {pct(m['f1'])} | {pct(m['yes_rate_distractor'])} | {pct(m['yes_rate_gold'])} |")
        out += ["", f"McNemar CD vs calibrated baseline: {P['mcnemar_cd_vs_calibrated']}; CD vs raw baseline: {P['mcnemar_cd_vs_baseline']}; calibrated vs raw: {P['mcnemar_calibrated_vs_baseline']}. CD (α, τ) chosen per fold: {P['cd_chosen']}.", "",
                "| sub-category | n | baseline | calibrated | CD |", "|---|---|---|---|---|"] + [f"| {s} | {v['n']} | {pct(v['base'])} | {pct(v['calib'])} | {pct(v['cd'])} |" for s, v in P["by_sub"].items()] + [""]
    if G:
        G = G[0]; out += ["## Design C2: free-form answering without options, VCD-style contrastive decoding", "",
        "| α | gold text in output | distractor text in output | mean length (words) | non-ASCII outputs | McNemar vs α=0 |", "|---|---|---|---|---|---|"]
        for k, v in G.items():
            if k in ("by_task", "examples"): continue
            out.append(f"| {k} | {pct(v['hit_gold'])} | {pct(v['hit_distractor'])} | {v['mean_len_words']:.1f} | {pct(v.get('non_ascii_rate', 0))} | {v['mcnemar_vs_a0']} |")
        out += ["", "By task (gold hit): " + json.dumps(G["by_task"]), "", "Examples:", ""] + [f"* gold = “{e['gold']}” → " + " | ".join(f"α={k}: “{v}”" for k, v in e["outputs"].items()) for e in G["examples"]] + [""]
open("results/DESIGNS.md", "w").write("\n".join(out)); print("\n".join(out))
