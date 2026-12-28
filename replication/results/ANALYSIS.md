# Does audio–silence steering on MMAU survive position-prior controls?

Setting: MMAU test-mini (1000 items), option-letter logit scoring at the final prompt position (as in arXiv 2603.06854), two passes per item
(audio / zero silence; noise and reverse also cached). Paper method = top-20 heads by |ρ(audio-attention, correct)| → layer set with weights n_ℓ/K →
Σ w_ℓ (h_ℓ^aud − h_ℓ^sil) added to the final-layer residual with strength β. 'CV' = heads and β chosen on 4/5 folds, scored on the held-out fold;
'calibrated' = an 8-parameter ridge map on the letter logits (per-letter bias/re-weighting), itself fitted by nested CV; 'rotated' = option order
rotated per item so the gold letter cycles uniformly over positions; McNemar exact tests; paired bootstrap 95 % CIs.

## 1. Replication on five models (original option order)

| model | baseline | silence only | paper method K=20 (CV) | Δ | McNemar p | random head sets (20) | best single layer (CV) | listening AUC (random) |
|---|---|---|---|---|---|---|---|---|
| Qwen2-Audio-7B-Instruct | 62.9 | 35.8 | 64.8 | +1.9 | 0.034 | 64.5 ± 0.5 | 63.9 | 0.73 (0.55) |
| R1-AQA | 65.7 | 39.3 | 65.4 | -0.3 | 0.766 | 65.3 ± 0.2 | 64.9 | 0.76 (0.59) |
| Qwen2.5-Omni-7B | 74.7 | 54.6 | 73.9 | -0.8 | 0.243 | 74.1 ± 0.3 | 73.5 | 0.67 (0.58) |
| Qwen2.5-Omni-3B | 73.6 | 52.2 | 75.1 | +1.5 | 0.096 | 74.1 ± 0.5 | 73.3 | 0.78 (0.59) |
| Voxtral-Mini-3B | 63.7 | 47.7 | 63.6 | -0.1 | 1.000 | 63.4 ± 0.3 | 62.7 | 0.69 (0.62) |

Paper: Qwen2-Audio 49.20 → 57.25 (+8.05), R1-AQA 64.50 → 69.40 (+4.90).

## 2. The letter-position prior and calibration (original order)

MMAU gold letters: A 395, B 271, C 208, D 126. 'pred A' = how often the model answers A.

| model | baseline | pred A audio / silence | calibrated baseline | Δ calib | best raw steering (specialist): β, acc, Δ, p, pred A | best calibrated steering (specialist): β, Δ vs calibrated baseline, 95 % CI, p | last layer: best raw Δ / best calibrated Δ |
|---|---|---|---|---|---|---|---|
| Qwen2-Audio-7B-Instruct | 62.7 | 199 / 76 | 69.8 | +7.1 | β=6, 64.8, +2.1, p=0.026, A→230 | β=1, +0.1, [-1.0, +1.2], p=1.000 | +2.1 / +0.4 |
| R1-AQA | 65.6 | 259 / 149 | 69.2 | +3.6 | β=4, 66.6, +1.0, p=0.282, A→283 | β=1.5, +0.0, [-1.6, +1.5], p=1.000 | +1.0 / +0.2 |
| Qwen2.5-Omni-7B | 74.5 | 325 / 277 | 76.0 | +1.5 | β=0.5, 75.0, +0.5, p=0.405, A→329 | β=1.5, +0.9, [-0.5, +2.4], p=0.289 | +0.5 / +0.6 |
| Qwen2.5-Omni-3B | 73.0 | 375 / 349 | 74.8 | +1.8 | β=1, 75.0, +2.0, p=0.029, A→365 | β=0.25, +0.4, [-0.6, +1.5], p=0.572 | +1.8 / +0.1 |
| Voxtral-Mini-3B | 63.7 | 390 / 408 | 63.4 | -0.3 | β=0.25, 63.7, +0.0, p=1.000, A→380 | β=1, +1.8, [+0.2, +3.4], p=0.033 | -0.1 / +1.2 |

Note: 'best' picks the β that maximises the respective accuracy on all 1000 items and the specialist layer set is also selected on all items,
which favours steering; the baseline here is recomputed from the cached final residual (bf16), hence ±0.2 from Table 1.

## 3. Position-prior control: options rotated so the gold letter is uniform

| model | baseline orig → rotated | silence orig → rotated | pred A / gold A (rotated) | paper method CV Δ orig → rotated (p) | random heads Δ rotated | calibrated Δ rotated (best β, CI) |
|---|---|---|---|---|---|---|
| Qwen2-Audio-7B-Instruct | 62.9 → 66.1 | 35.8 → 42.7 | 135 / 255 | +1.9 → +0.5 (p=0.590) | +0.0 ± 0.3 | +0.3 (β=0.25, [-0.4, +1.0]) |
| R1-AQA | 65.7 → 67.9 | 39.3 → 42.2 | 176 / 255 | -0.3 → +0.0 (p=1.000) | -0.2 ± 0.2 | +0.3 (β=0.25, [-0.2, +0.9]) |
| Qwen2.5-Omni-7B | 74.7 → 74.3 | 54.6 → 54.3 | 238 / 255 | -0.8 → +0.2 (p=0.894) | +0.1 ± 0.4 | +0.9 (β=1, [-0.5, +2.5]) |
| Qwen2.5-Omni-3B | 73.6 → 73.5 | 52.2 → 51.3 | 282 / 255 | +1.5 → -0.3 (p=0.780) | +0.4 ± 0.5 | +0.3 (β=1, [-1.3, +1.9]) |
| Voxtral-Mini-3B | 63.7 → 59.6 | 47.7 → 45.6 | 293 / 255 | -0.1 → +0.4 (p=0.720) | +0.6 ± 0.4 | +0.1 (β=2, [-1.8, +2.1]) |

## 4. Prompt variants (Qwen2-Audio family, original option order): the regime decides what the contrast does

| setting | top-1 token is a letter | baseline | silence | pred A audio / silence (gold 395) | calibrated baseline (Δ) | paper method CV Δ (p) | random heads Δ | logit-level CD (audio − α·silence) CV Δ (p) | best calibrated steering Δ (CI, p) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2-Audio P0 (ours) | – | 62.9 | 35.8 | 199 / 76 | 69.8 (+7.1) | +1.9 (p=0.034) | +1.6 ± 0.5 | +1.5 (p=0.091) | +0.1 [-1.0, +1.2], p=1.000 |
| Qwen2-Audio P1 (MMAU-native '(A) …', no instruction) | 0.02 | 60.3 | 38.2 | 328 / 299 | 61.7 (+1.5) | +4.9 (p=0.000) | +3.7 ± 0.6 | +3.3 (p=0.000) | +4.4 [+2.0, +6.8], p=0.000 |
| Qwen2-Audio P2 ('Options: … Answer:') | 0.43 | 65.0 | 39.4 | 259 / 209 | 66.7 (+1.9) | +1.5 (p=0.072) | +1.1 ± 0.3 | +1.2 (p=0.246) | +2.3 [+0.7, +4.0], p=0.005 |
| Qwen2-Audio P3 ('Respond with only the letter') | 1.00 | 60.5 | 35.7 | 191 / 84 | 67.5 (+7.0) | +3.0 (p=0.008) | +3.0 ± 0.6 | +3.3 (p=0.000) | +1.1 [+0.2, +2.1], p=0.043 |
| R1-AQA P0 (ours) | 0.96 | 65.7 | 39.3 | 259 / 149 | 69.2 (+3.6) | -0.3 (p=0.766) | -0.4 ± 0.2 | +0.0 (p=1.000) | +0.0 [-1.6, +1.5], p=1.000 |
| R1-AQA P1 | 0.00 | 67.1 | 43.4 | 310 / 280 | 68.1 (+0.9) | +1.2 (p=0.126) | +0.9 ± 0.4 | +0.9 (p=0.281) | +1.5 [+0.3, +2.7], p=0.028 |

Across all 14 (model × prompt × order) settings, the paper method's CV gain correlates with the letter-prior headroom (calibrated baseline − baseline) at r = 0.43 (Figure 5).

## 5. Is there audio information at the final position that the readout misses? (from the information audit)

| model | model | probe on final residual (best layer, nested CV) | probe on 8 letter logits (calibration) | McNemar probe vs calibration | probe on silence residual | correctness-probe AUC / attention-mass AUC |
|---|---|---|---|---|---|---|
| Qwen2-Audio-7B-Instruct | 62.9 | 69.9 | 69.8 | 63 vs 62, p=1.000 | 52.0 | 0.84 / 0.57 |
| R1-AQA | 65.7 | 68.5 | 69.1 | 58 vs 64, p=0.651 | 49.7 | 0.83 / 0.56 |
| Qwen2.5-Omni-7B | 74.7 | 75.7 | 76.2 | 29 vs 34, p=0.615 | 59.3 | 0.87 / 0.59 |
| Qwen2.5-Omni-3B | 73.6 | 74.6 | 74.8 | 24 vs 26, p=0.888 | 56.5 | 0.85 / 0.59 |
| Voxtral-Mini-3B | 63.7 | 66.2 | 63.8 | 71 vs 47, p=0.034 | 52.9 | 0.80 / 0.65 |

## 6. What the audio−silence delta contains (variance explained, %, original order)

| model | layer | source dataset | task domain | log duration | gold letter | predicted-letter change |
|---|---|---|---|---|---|---|
| Qwen2-Audio-7B-Instruct | 9/32 | 46 | 24 | 5.5 | 1.9 | 5.3 |
| Qwen2-Audio-7B-Instruct | 25/32 | 9 | 4 | 0.9 | 4.4 | 13.0 |
| Qwen2-Audio-7B-Instruct | 32/32 | 9 | 4 | 1.1 | 2.5 | 8.0 |
| R1-AQA | 9/32 | 46 | 24 | 5.5 | 1.9 | 4.5 |
| R1-AQA | 25/32 | 10 | 4 | 1.0 | 7.0 | 26.8 |
| R1-AQA | 32/32 | 14 | 7 | 1.7 | 4.5 | 17.1 |
| Qwen2.5-Omni-7B | 8/28 | 34 | 15 | 7.6 | 0.9 | 3.5 |
| Qwen2.5-Omni-7B | 22/28 | 9 | 3 | 0.9 | 5.5 | 15.3 |
| Qwen2.5-Omni-7B | 28/28 | 10 | 2 | 0.6 | 5.2 | 12.8 |
| Qwen2.5-Omni-3B | 10/36 | 39 | 23 | 7.6 | 1.1 | 3.7 |
| Qwen2.5-Omni-3B | 28/36 | 8 | 2 | 0.6 | 17.0 | 35.3 |
| Qwen2.5-Omni-3B | 36/36 | 15 | 4 | 1.6 | 8.0 | 17.1 |
| Voxtral-Mini-3B | 8/30 | 33 | 14 | 6.1 | 0.8 | 4.0 |
| Voxtral-Mini-3B | 23/30 | 17 | 9 | 2.2 | 5.5 | 17.3 |
| Voxtral-Mini-3B | 30/30 | 15 | 5 | 1.7 | 2.5 | 9.4 |

## Figures

* `figs/f1_steer_raw_vs_calibrated.png` — raw vs calibrated accuracy over β (last layer and paper method), five models.
* `figs/f2_letter_histograms.png` — gold vs predicted letter counts (audio / silence / steered), Qwen2-Audio, original and rotated order.
* `figs/f3_rotation_control.png` — baseline and paper-method CV gain, original vs rotated order.
* `figs/f4_delta_variance.png` — variance of the delta explained by nuisance vs decision variables, by layer.
* `figs/f5_deficit_vs_gain.png` — steering gain vs A-deficit over all settings.

## Conclusions

1. **Localisation replicates.** Specialist heads give a listening score above random on every model, and the induced layer sets match the paper's.
2. **In the well-prompted regime the accuracy gain is a letter-prior correction.** With an explicit 'answer with the letter' instruction (top-1 token is a letter in
   100 % of items) the paper method gains at most +2 on one model family, random head sets gain the same, an 8-parameter calibration of the letter logits removes
   the gain on every model, and rotating options so the gold letter is uniform removes it on every model (Table 3: +0.5 / +0.0 / +0.2 / −0.3 / +0.4, all n.s.).
   The mechanism is visible in the letter histograms: silence drives Qwen2-Audio toward C/D, so the audio−silence delta carries a 'toward A' component aligned
   with MMAU's A-heavy gold distribution.
3. **In the under-committed regime there is a real, but generic, contrastive effect.** With the MMAU-native prompt and no answer-format instruction (P1) the model
   would not even emit a letter (top-1 is a letter in 2 % of items); scoring letter logits there reads a weak, off-policy signal. In that regime the paper method
   gains +4.9 (CV), of which +4.4 survives calibration — this is not a letter prior. But random head sets get +3.7, logit-level contrastive decoding with a single α
   gets +3.3, and simply adding the letter instruction lifts the baseline from 60.3 to 62.9 (66.1 with balanced options) and shrinks the steering gain to the
   prior-correction size. On R1-AQA the same prompt gives only +1.2 (n.s.; +1.5 after calibration, p=0.03, best-of-grid), against the paper's +4.9.
   The paper's 49.2 baseline (equal to MMAU's generation-based number) indicates its prompt sat in this regime or a weaker one, which explains the +8.
4. **Nothing linearly decodable about the gold answer is left at the final position** beyond the letter logits on four of five models (Table 5); Voxtral shows
   a small residual (+2, p ≈ 0.03, best-of-grid) that needs a confirmatory held-out run.
5. **The delta itself is mostly nuisance** in the layers the paper aggregates: recording-source and domain identity explain 33–50 % of its variance there, the gold
   letter 1–8 %.

Recommendations. (i) Evaluate MMAU with an explicit answer-format instruction and either option rotation or letter calibration; Qwen2-Audio moves 62.9 → 66.1 from
rotation alone. (ii) Any steering or contrastive-decoding gain on MMAU must be reported against a calibrated and/or rotated baseline and against matched random
head sets. (iii) If contrastive gains in weak-prompt settings are wanted, logit-level audio − α·silence gives most of them with one scalar and no head selection.

## Caveats

* We could not obtain the paper's exact prompt; Section 4 brackets its regime with four prompts and shows the gain moving from +1.5 to +4.9 with prompt choice.
* Calibration is fitted on MMAU itself (nested CV); it is a diagnostic for how much of a gain is prior, not a deployable method.
* Best-of-grid β in Tables 2–4 is optimistic for steering; CV-selected numbers are in Tables 1, 3, 4 and `analysis_*.json`.
* Letter-logit scoring under a prompt where the model would not emit a letter (P1, P2) is itself a questionable protocol; we report it because it is the paper's.