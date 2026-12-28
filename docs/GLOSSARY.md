# Glossary and notation

**Models.** Q2A = Qwen2-Audio-7B-Instruct; R1-AQA = mispeech/r1-aqa (a Qwen2-Audio fine-tune); Omni-7B / Omni-3B =
Qwen2.5-Omni Thinker; Voxtral = Voxtral-Mini-3B-2507.

**Item, row, rotation.** An item is one MMAU question. A row is one item under one cyclic rotation of its options
(`r = 0` is the original order). K is the number of options; all K rotations are scored.

**Letter logits, first-token scoring.** The logits of the option letters at the first generated token. The answer
is the argmax. "Letter prior" is the model's preference for a letter position independent of content (MMAU gold
letters are A/B/C/D = 395/271/208/126, and silence shifts predictions toward C/D).

**Calibration (8-parameter).** A ridge map on the letter logits (per-letter bias and re-weighting) fitted by nested
cross-validation; used in experiment 1 to measure how much of a gain is letter-prior correction.

**Label-free silence-prior debias (`debias_B`).** Per-letter bias estimated from the model's own predictions on
silent input, subtracted from the letter logits. Needs no labels; `debias20` uses 20 items to estimate it.

**Conditions.** X = audio, Q = question, O = options, N = neutral text, S = silence, M = mismatched audio.
`B` = X Q O (baseline); `B_S` = S Q O; `B_M` = M Q O; `F` = Q X O; `FQ` = Q X Q O; `RQ` = reworded question first;
`FN` = N X Q O; `L` = X Q X Q O (re-listen); `RR` = X X Q Q O (repeat audio, question once at the end); `LN` = X N X Q O;
`LS` = X Q S Q O; `LM` = X Q M Q O; `B_dup` = B encoded as a two-segment batch (numeric control).

**Silence-wrong subset.** Items whose silence prediction at r = 0 is wrong. "Stable" = wrong under every rotation.

**Equal-budget baselines.** `perm3_B` averages letter logits over three rotations (3 passes); `perm_agg_B` over all K;
`cd_B` = `2 z_B - z_{B_S}`; `avg_BL` averages B and L; `pool_vote` votes over a fixed pool of templates.

**Signals (experiments 4-5).** a = argmax B, b = argmax L; `d_c = z_c(b) - z_c(a)` under condition c; `G = -d_B`
(the margin by which B prefers its own answer); `DeltaS = d_B - d_{B_S}` (does real audio, relative to silence,
favour b); `DeltaM = d_B - d_{B_M}`; `u = 1[b = gold] - 1[a = gold]` (utility of switching). P0 = offline support
analysis on same-wrong rows; P1 = question-first family; P2 = re-listen family.

**Listening AUC, specialist heads.** AUC of a head's attention mass on the audio span for predicting a correct answer;
the top-20 heads by |correlation| are the "specialist" heads of arXiv 2603.06854; "random heads" = 20 random sets.

**Lens.** Applying the final norm and the lm_head letter rows to an intermediate-layer residual.

**Statistics.** Delta pp = accuracy difference in percentage points; CI = 10k paired cluster bootstrap over audio
files; p = cluster sign-flip; Holm = step-down correction over a round's pre-registered comparisons;
wrong->right / right->wrong / wrong->wrong = how the intervention changed predictions relative to its own baseline.

**Published methods (experiment 6).** MATA = attention re-weighting toward audio tokens in middle layers;
AAD = audio-aware decoding, logit contrast against the silent input; TCD = temporal contrastive decoding against a
time-blurred audio (slow path), gated; VTI-audio = steering the audio encoder's latents toward the mean difference
between clean and masked audio; crop = attention-guided temporal crop re-encoded as a second segment (`XC`);
sink neutralisation = replacing high-norm audio tokens (encoder "sink" frames) by the mean; prompt_vote5 = majority
vote over five prompt programs (acoustic, counterfactual, elimination, P3, default).

**Encoder sink frames.** Audio-encoder output frames with norms far above the median that emerge at layer 21 of 32
in all three models; they appear in 96-100 % of rows and are inert under neutralisation.
