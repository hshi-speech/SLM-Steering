"""Assemble results/ANALYSIS.md: the Step-1 'does the steering gain survive controls?' analysis."""
import json, os, re, numpy as np
from scipy.stats import binomtest
ORIG = [("Qwen2-Audio-7B-Instruct","q2a_instruct"),("R1-AQA","r1aqa"),("Qwen2.5-Omni-7B","qwen25omni"),("Qwen2.5-Omni-3B","omni3b"),("Voxtral-Mini-3B","voxtral")]
PROMPTS = [("Qwen2-Audio P0 (ours)","q2a_instruct"),("Qwen2-Audio P1 (MMAU-native '(A) …', no instruction)","q2a_instruct_P1"),("Qwen2-Audio P2 ('Options: … Answer:')","q2a_instruct_P2"),("Qwen2-Audio P3 ('Respond with only the letter')","q2a_instruct_P3"),("R1-AQA P0 (ours)","r1aqa"),("R1-AQA P1","r1aqa_P1")]
J = lambda p: json.load(open(p)) if os.path.exists(p) else None
pct = lambda x: f"{100*x:.1f}"; pp = lambda x: f"{100*x:+.1f}"
KEY = "K=20/steer/raw/silence"
def top1_letter_frac(tag):
    p = f"cache/run_{tag}.log"
    if os.path.exists(p):
        m = re.search(r"top-1 next token is an option letter \(audio\): ([0-9.]+)", open(p).read())
        if m: return float(m.group(1))
    cp = f"cache/mmau_{tag}.pt"
    if os.path.exists(cp):
        import torch
        d = torch.load(cp, map_location="cpu", weights_only=False)
        if "TOP1" in d and d.get("family") in ("qwen2audio", "qwenomni"):
            return float(((d["TOP1"] >= 32) & (d["TOP1"] <= 39)).float().mean())
    return None
out = ["# Does audio–silence steering on MMAU survive position-prior controls?", "",
"Setting: MMAU test-mini (1000 items), option-letter logit scoring at the final prompt position (as in arXiv 2603.06854), two passes per item",
"(audio / zero silence; noise and reverse also cached). Paper method = top-20 heads by |ρ(audio-attention, correct)| → layer set with weights n_ℓ/K →",
"Σ w_ℓ (h_ℓ^aud − h_ℓ^sil) added to the final-layer residual with strength β. 'CV' = heads and β chosen on 4/5 folds, scored on the held-out fold;",
"'calibrated' = an 8-parameter ridge map on the letter logits (per-letter bias/re-weighting), itself fitted by nested CV; 'rotated' = option order",
"rotated per item so the gold letter cycles uniformly over positions; McNemar exact tests; paired bootstrap 95 % CIs.", ""]
# ---- Table 1 replication
out += ["## 1. Replication on five models (original option order)", "",
"| model | baseline | silence only | paper method K=20 (CV) | Δ | McNemar p | random head sets (20) | best single layer (CV) | listening AUC (random) |", "|---|---|---|---|---|---|---|---|---|"]
for n, t in ORIG:
    a = J(f"results/analysis_{t}.json")
    if a is None: continue
    s = a["specialist"][KEY]; li = a["specialist"]["K=20/listening"]
    out.append(f"| {n} | {pct(a['baseline']['acc'])} | {pct(a['silence_only']['acc'])} | {pct(s['cv_acc'])} | {pp(s['cv_acc']-a['baseline']['acc'])} | {s['mcnemar_p']:.3f} | {pct(s['random_cv_mean'])} ± {s['random_cv_std']*100:.1f} | {pct(a['steering']['single_layer/raw/silence']['cv_acc'])} | {li['auc']:.2f} ({li['random_auc_mean']:.2f}) |")
out += ["", "Paper: Qwen2-Audio 49.20 → 57.25 (+8.05), R1-AQA 64.50 → 69.40 (+4.90).", ""]
# ---- Table 2 calibration
out += ["## 2. The letter-position prior and calibration (original order)", "",
"MMAU gold letters: A 395, B 271, C 208, D 126. 'pred A' = how often the model answers A.", "",
"| model | baseline | pred A audio / silence | calibrated baseline | Δ calib | best raw steering (specialist): β, acc, Δ, p, pred A | best calibrated steering (specialist): β, Δ vs calibrated baseline, 95 % CI, p | last layer: best raw Δ / best calibrated Δ |", "|---|---|---|---|---|---|---|---|"]
for n, t in ORIG:
    c = J(f"results/calib_steer_{t}.json")
    if c is None: continue
    b = c["baseline"]; sr = c["steer"]["specialist_raw"]; br = sr["best_raw"]; bc = sr["best_calibrated"]; ll = c["steer"]["last_layer"]
    out.append(f"| {n} | {pct(b['acc'])} | {b['predA']} / {b['predA_silence']} | {pct(b['calibrated_acc'])} | {pp(b['calibrated_acc']-b['acc'])} | β={br['beta']}, {pct(br['acc'])}, {pp(br['acc']-b['acc'])}, p={br['mcnemar_p']:.3f}, A→{br['predA']} | β={bc['beta']}, {pp(bc['gain_vs_calibrated_baseline'])}, [{pp(bc['boot95'][0])}, {pp(bc['boot95'][1])}], p={bc['calibrated_mcnemar_p']:.3f} | {pp(ll['best_raw']['acc']-b['acc'])} / {pp(ll['best_calibrated']['gain_vs_calibrated_baseline'])} |")
out += ["", "Note: 'best' picks the β that maximises the respective accuracy on all 1000 items and the specialist layer set is also selected on all items,",
"which favours steering; the baseline here is recomputed from the cached final residual (bf16), hence ±0.2 from Table 1.", ""]
# ---- Table 3 rotation
out += ["## 3. Position-prior control: options rotated so the gold letter is uniform", "",
"| model | baseline orig → rotated | silence orig → rotated | pred A / gold A (rotated) | paper method CV Δ orig → rotated (p) | random heads Δ rotated | calibrated Δ rotated (best β, CI) |", "|---|---|---|---|---|---|---|"]
for n, t in ORIG:
    ao, ar, cr = J(f"results/analysis_{t}.json"), J(f"results/analysis_{t}_rot.json"), J(f"results/calib_steer_{t}_rot.json")
    if ao is None or ar is None: continue
    so, sr_ = ao["specialist"][KEY], ar["specialist"][KEY]
    cal = f"{pp(cr['steer']['specialist_raw']['best_calibrated']['gain_vs_calibrated_baseline'])} (β={cr['steer']['specialist_raw']['best_calibrated']['beta']}, [{pp(cr['steer']['specialist_raw']['best_calibrated']['boot95'][0])}, {pp(cr['steer']['specialist_raw']['best_calibrated']['boot95'][1])}])" if cr else "–"
    pa = f"{cr['baseline']['predA']} / {cr['baseline']['goldA']}" if cr else "–"
    out.append(f"| {n} | {pct(ao['baseline']['acc'])} → {pct(ar['baseline']['acc'])} | {pct(ao['silence_only']['acc'])} → {pct(ar['silence_only']['acc'])} | {pa} | {pp(so['cv_acc']-ao['baseline']['acc'])} → {pp(sr_['cv_acc']-ar['baseline']['acc'])} (p={sr_['mcnemar_p']:.3f}) | {pp(sr_['random_cv_mean']-ar['baseline']['acc'])} ± {sr_['random_cv_std']*100:.1f} | {cal} |")
out.append("")
# ---- Table 4 prompts
out += ["## 4. Prompt variants (Qwen2-Audio family, original option order): the regime decides what the contrast does", "",
"| setting | top-1 token is a letter | baseline | silence | pred A audio / silence (gold 395) | calibrated baseline (Δ) | paper method CV Δ (p) | random heads Δ | logit-level CD (audio − α·silence) CV Δ (p) | best calibrated steering Δ (CI, p) |", "|---|---|---|---|---|---|---|---|---|---|"]
for n, t in PROMPTS:
    a, c = J(f"results/analysis_{t}.json"), J(f"results/calib_steer_{t}.json")
    if a is None or c is None: continue
    s = a["specialist"][KEY]; b = c["baseline"]; bc = c["steer"]["specialist_raw"]["best_calibrated"]; fr = top1_letter_frac(t)
    cd = a["contrastive_decoding"]["silence"]
    out.append(f"| {n} | {('%.2f' % fr) if fr is not None else '–'} | {pct(a['baseline']['acc'])} | {pct(a['silence_only']['acc'])} | {b['predA']} / {b['predA_silence']} | {pct(b['calibrated_acc'])} ({pp(b['calibrated_acc']-b['acc'])}) | {pp(s['cv_acc']-a['baseline']['acc'])} (p={s['mcnemar_p']:.3f}) | {pp(s['random_cv_mean']-a['baseline']['acc'])} ± {s['random_cv_std']*100:.1f} | {pp(cd['cv_acc']-a['baseline']['acc'])} (p={cd['mcnemar_p']:.3f}) | {pp(bc['gain_vs_calibrated_baseline'])} [{pp(bc['boot95'][0])}, {pp(bc['boot95'][1])}], p={bc['calibrated_mcnemar_p']:.3f} |")
pts = J("results/figs/f5_points.json")
if pts:
    xs = np.array([p[1] for p in pts]); ys = np.array([p[2] for p in pts]); r = np.corrcoef(xs, ys)[0, 1]
    out += ["", f"Across all {len(pts)} (model × prompt × order) settings, the paper method's CV gain correlates with the letter-prior headroom (calibrated baseline − baseline) at r = {r:.2f} (Figure 5)."]
out.append("")
# ---- Table 5 readout probes
out += ["## 5. Is there audio information at the final position that the readout misses? (from the information audit)", "",
"| model | model | probe on final residual (best layer, nested CV) | probe on 8 letter logits (calibration) | McNemar probe vs calibration | probe on silence residual | correctness-probe AUC / attention-mass AUC |", "|---|---|---|---|---|---|---|"]
for n, t in ORIG:
    r = J(f"results/audit_readout_{t}.json")
    if r is None: continue
    g = np.array(r["gold"]); pa = np.array(r["per_example"]["audio"]["nested"]) == g; pc = np.array(r["per_example"]["logits_audio"]["nested"]) == g
    n01, n10 = int((pa & ~pc).sum()), int((~pa & pc).sum()); p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    out.append(f"| {n} | {pct(r['acc_model']['audio'])} | {pct(r['nested']['audio']['acc'])} | {pct(r['calib']['logits_audio'])} | {n01} vs {n10}, p={p:.3f} | {pct(r['nested']['silence']['acc'])} | {max(r['correctness_auc']['audio']):.2f} / {max(r.get('att_mass_auc', [float('nan')])):.2f} |")
out.append("")
# ---- Table 6 delta composition (compact)
out += ["## 6. What the audio−silence delta contains (variance explained, %, original order)", "",
"| model | layer | source dataset | task domain | log duration | gold letter | predicted-letter change |", "|---|---|---|---|---|---|---|"]
for n, t in ORIG:
    d = J(f"results/audit_delta_{t}.json")
    if d is None: continue
    L = len(d["r2"]["task"])
    for l in [L // 4, 3 * L // 4, L - 1]:
        out.append(f"| {n} | {l+1}/{L} | {d['r2']['dataset'][l]*100:.0f} | {d['r2']['task'][l]*100:.0f} | {d['r2']['logdur'][l]*100:.1f} | {d['r2']['gold'][l]*100:.1f} | {d['r2']['pred_change'][l]*100:.1f} |")
out += ["", "## Figures", "",
"* `figs/f1_steer_raw_vs_calibrated.png` — raw vs calibrated accuracy over β (last layer and paper method), five models.",
"* `figs/f2_letter_histograms.png` — gold vs predicted letter counts (audio / silence / steered), Qwen2-Audio, original and rotated order.",
"* `figs/f3_rotation_control.png` — baseline and paper-method CV gain, original vs rotated order.",
"* `figs/f4_delta_variance.png` — variance of the delta explained by nuisance vs decision variables, by layer.",
"* `figs/f5_deficit_vs_gain.png` — steering gain vs A-deficit over all settings.", "",
"## Conclusions", "",
"1. **Localisation replicates.** Specialist heads give a listening score above random on every model, and the induced layer sets match the paper's.",
"2. **In the well-prompted regime the accuracy gain is a letter-prior correction.** With an explicit 'answer with the letter' instruction (top-1 token is a letter in",
"   100 % of items) the paper method gains at most +2 on one model family, random head sets gain the same, an 8-parameter calibration of the letter logits removes",
"   the gain on every model, and rotating options so the gold letter is uniform removes it on every model (Table 3: +0.5 / +0.0 / +0.2 / −0.3 / +0.4, all n.s.).",
"   The mechanism is visible in the letter histograms: silence drives Qwen2-Audio toward C/D, so the audio−silence delta carries a 'toward A' component aligned",
"   with MMAU's A-heavy gold distribution.",
"3. **In the under-committed regime there is a real, but generic, contrastive effect.** With the MMAU-native prompt and no answer-format instruction (P1) the model",
"   would not even emit a letter (top-1 is a letter in 2 % of items); scoring letter logits there reads a weak, off-policy signal. In that regime the paper method",
"   gains +4.9 (CV), of which +4.4 survives calibration — this is not a letter prior. But random head sets get +3.7, logit-level contrastive decoding with a single α",
"   gets +3.3, and simply adding the letter instruction lifts the baseline from 60.3 to 62.9 (66.1 with balanced options) and shrinks the steering gain to the",
"   prior-correction size. On R1-AQA the same prompt gives only +1.2 (n.s.; +1.5 after calibration, p=0.03, best-of-grid), against the paper's +4.9.",
"   The paper's 49.2 baseline (equal to MMAU's generation-based number) indicates its prompt sat in this regime or a weaker one, which explains the +8.",
"4. **Nothing linearly decodable about the gold answer is left at the final position** beyond the letter logits on four of five models (Table 5); Voxtral shows",
"   a small residual (+2, p ≈ 0.03, best-of-grid) that needs a confirmatory held-out run.",
"5. **The delta itself is mostly nuisance** in the layers the paper aggregates: recording-source and domain identity explain 33–50 % of its variance there, the gold",
"   letter 1–8 %.", "",
"Recommendations. (i) Evaluate MMAU with an explicit answer-format instruction and either option rotation or letter calibration; Qwen2-Audio moves 62.9 → 66.1 from",
"rotation alone. (ii) Any steering or contrastive-decoding gain on MMAU must be reported against a calibrated and/or rotated baseline and against matched random",
"head sets. (iii) If contrastive gains in weak-prompt settings are wanted, logit-level audio − α·silence gives most of them with one scalar and no head selection.", "",
"## Caveats", "",
"* We could not obtain the paper's exact prompt; Section 4 brackets its regime with four prompts and shows the gain moving from +1.5 to +4.9 with prompt choice.",
"* Calibration is fitted on MMAU itself (nested CV); it is a diagnostic for how much of a gain is prior, not a deployable method.",
"* Best-of-grid β in Tables 2–4 is optimistic for steering; CV-selected numbers are in Tables 1, 3, 4 and `analysis_*.json`.",
"* Letter-logit scoring under a prompt where the model would not emit a letter (P1, P2) is itself a questionable protocol; we report it because it is the paper's."]
open("results/ANALYSIS.md", "w").write("\n".join(out)); print("\n".join(out)[:3000])
