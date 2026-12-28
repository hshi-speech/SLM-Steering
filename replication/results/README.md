# Audio–silence steering (arXiv 2603.06854) replicated on five LALMs, MMAU test-mini (1000)

Setup: option-letter logit scoring at the final prompt position; four forward passes per example
(audio / zero-silence / white-noise −40 dBFS / time-reversed). Final-position residuals for all layers, letter
logits, and per-head audio-attention mass are cached (`cache_multi.py` → `cache/mmau_*.pt`); every steering
variant is evaluated offline (`analyze.py` → `analysis_*.json`, `compare.py`, `subcat.py`). All hyper-parameters
(α, β, layer, head set) are chosen by 5-fold CV and evaluated on held-out folds; McNemar p vs. baseline.
"Paper method" = top-20 heads by |ρ(audio-attn, correct)| → layer set L with weights n_ℓ/K → Σ w_ℓ(h_ℓ^aud − h_ℓ^sil)
added to the final-layer residual with strength β. "Random heads" = same pipeline with 20 random head sets.

| model | baseline | silence-only | paper method (CV) | random heads | best variant (CV) | listening AUC (random) |
|---|---|---|---|---|---|---|
| Qwen2-Audio-7B-Instruct (paper's model) | 62.9 | 35.8 | 64.8 (p=0.034); norm-matched 65.2 (p=0.025) | 64.5 ± 0.5 | 65.2 | 0.73 (0.55), flip-test p=2e-8 |
| R1-AQA (paper's model) | 65.7 | 39.3 | 65.4 (p=0.77) | 65.3 ± 0.2 | 66.8 all-layers/noise (p=0.19) | 0.76 (0.59), flip-test p=7e-9 |
| Qwen2.5-Omni-7B | 74.7 | 54.6 | 73.9 (p=0.24) | 74.1 ± 0.3 | 75.5 single-layer/noise (p=0.41) | 0.67 (0.59), flip-test n.s. |
| Qwen2.5-Omni-3B | 73.6 | 52.2 | 75.1 (p=0.096) | 74.1 ± 0.5 | 75.1 | 0.78 (0.59), flip-test n.s. |
| Voxtral-Mini-3B | 63.7 | 47.7 | 63.6 (p=1) | 63.4 ± 0.3 | 64.1 (p=0.45) | 0.69 (0.62), flip-test p=0.01 |

Paper reports +8.05 (Qwen2-Audio, 49.2→57.3) and +4.90 (R1-AQA, 64.5→69.4). Our R1-AQA baseline matches theirs;
our Qwen2-Audio baseline is much higher (prompt: "Answer with the option's letter ... directly").

Findings
* Localization replicates: on Qwen2-Audio the induced K=20 layer set is {15–24, 26, 27} vs. the paper's {14, 18–24, 26};
  the listening score beats random heads on every model and passes the audio/silence flip test on the two Qwen2-Audio models.
* Accuracy gains do not replicate at the reported size: +1.9/+2.3 on Qwen2-Audio-Instruct (significant but random head
  sets give +1.6), nothing significant on the other four. Oracle over every (layer, β) never exceeds baseline +1.5.
* Where it helps (Qwen2-Audio), gains sit in prosody/attribute skills: Emotion State summarisation +13.6, Rhythm & Tempo +13.0,
  Counting +6.9; losses in Acoustic Scene Reasoning −8.3.
* Logit-level contrastive decoding (audio − α·silence) is never better than residual steering and never significant.
* Residual norms grow ~100× from layer 1 to the last layer in every model, so with a single β the mid-layer deltas the
  paper aggregates are numerically negligible at the final layer; norm-matching them did not change conclusions.

## Information audit (2026-12-18) — see `AUDIT.md`

Question: is there audio information inside these models that MMAU answers need but the readout misses, and what does the
audio−silence delta actually contain? Method: nested-CV ridge probes on cached final-position residuals (gold letter, correctness),
on pooled audio-token states (`cache_tokens.py`, question-free option-content probe via e5 option embeddings, domain/source probes),
variance decomposition of the delta, letter-prior calibration controls, and an option-rotation control run.

* Final-position probe beats the model by +1 to +7, but an 8-parameter calibration of the model's own letter logits recovers the same
  (McNemar n.s. on 4/5 models; Voxtral +2.4, p=0.03). The gap is the option-position prior (gold A/B/C/D = 395/271/208/126; Qwen2-Audio
  predicts A 201× with audio, 79× with silence), not unread audio information.
* Steering = partial prior correction: last-layer β=2 moves predicted A from 201→241 (+1.9); oracle A-bias +5.6; calibration +6.9.
  After calibration steering adds nothing on any model. With options rotated so gold is uniform, Qwen2-Audio baseline is 66.1 and
  steering never beats it (66.7 at β=0.5, 65.5 at β=2).
* Delta variance: early/mid layers 33–50 % source-dataset identity, 14–25 % domain, 5–10 % duration, 1–2 % gold letter; last quarter:
  9–17 % dataset, 2.5–8 % gold, 8–35 % decision change.
* Audio-token stream: domain 93–97 %, source dataset 81–85 % decodable; question-free option content 36–41 % vs text-prior control 36.1 %
  (strong only for speaker-role / sound-event / tone questions; nil for emotion-per-speaker, stress counting, tempo, music temporal).
* Correctness probe on the residual AUC 0.80–0.87 vs attention-mass 0.56–0.65: use the residual for adaptive gating.
* 102/1000 items wrong in all five models; hardest sub-categories (music Temporal 36 % wrong-in-all, Emotion Flip 30 %, Counting 28 %,
  Emotion State 25 %) show no readout gap and no pooled-token content: an encoding / pooling floor, not a steering target.

## Step-1 controls (2026-12-21) — see `ANALYSIS.md`, figures in `figs/`

Rotated-option control on all five models (`cache_multi.py --rotate`, gold letter uniform over positions), four prompt variants on
Qwen2-Audio (P0 ours / P1 MMAU-native no instruction / P2 "Options…Answer:" / P3 "only the letter") plus R1-AQA P1, calibrated-steering
curves for last-layer and K=20 specialist steering (`calib_steer.py`), logit-level CD, bootstrap CIs, McNemar.

* Rotation removes the paper method's gain on every model (+0.5 / +0.0 / +0.2 / −0.3 / +0.4, all n.s.); calibration leaves ≤ +0.9 n.s.
  Baselines move with rotation: Qwen2-Audio 62.9 → 66.1, R1-AQA 65.7 → 67.9, Voxtral 63.7 → 59.6 (it over-predicts A).
* Prompt regime decides what the contrast does. With a letter instruction (P0/P3, top-1 token is a letter 100 %) gains ≤ +3 and calibration
  removes them (P3 leaves +1.1, p=0.04). With the MMAU-native prompt and no instruction (P1, top-1 is a letter in 2 % of items; baseline 60.3)
  the paper method gains +4.9 of which +4.4 survives calibration: a genuine per-example contrastive effect, but random head sets get +3.7 and
  logit-level audio − α·silence gets +3.3; on R1-AQA the same prompt gives only +1.2 n.s. (paper: +4.9). The paper's 49.2 baseline places it in
  this regime; adding the instruction is worth more than steering.
* Conclusion: localisation replicates; the accuracy gain is prior correction in the well-prompted regime and generic contrastive decoding in the
  under-committed regime; in neither case is it specific to the specialist heads.

## Three post-audit steering designs (2026-12-21) — see `DESIGNS.md`; scripts `intervene.py`, `eval_interv.py`, `cd_open.py`, `eval_cd.py`

Qwen2-Audio-7B-Instruct, MMAU test-mini with rotated options (baseline 66.1, calibrated 67.7), strengths by 5-fold CV, McNemar, calibration
and correctness-probe gating as controls. All three are null:
* A, attention amplification toward the audio span (specialist K=20 per fold / random / all heads of specialist layers / all heads, bias 0.5–3):
  specialist −0.3 (p=0.61), random 0 to +0.3, all-heads collapses to 46 % at b=3; ≤ 15 predictions change for the 20-head sets.
* B, in-span token-level steering at layers 8–24 with domain-mean, nuisance-projected or silence-token references (β 0.1–0.8): −0.4 to +0.6, all n.s.,
  early layers hurt at β=0.8, calibrated Δ within ±0.5.
* C1, audio-POPE yes/no presence test (612 items): raw baseline 66.3 with 63 % yes on distractors; a CV threshold alone 74.2 (31 % yes on distractors);
  CD on top 75.7 (+1.5, p=0.24). C2, free-form answering with VCD-style CD: gold-text hit 12.3 → 11.6 → 11.1 for α = 0 / 0.5 / 1, no gain.
