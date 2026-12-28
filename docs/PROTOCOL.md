# Evaluation protocol

The protocol shared by experiments 2-6 (experiment 1 used a simpler version: original option order plus a
rotated control, 5-fold cross-validation for hyper-parameters, McNemar tests; see its README).

## Task and scoring

* MMAU test-mini, 1,000 items, 904 distinct audio files; K = 4 options for 948 items, 2 / 5 / 8 for 27 / 24 / 1.
* Prompt P0: audio, question, lettered options, "answer with the letter". The prediction is the option letter with
  the highest first-token logit (all three models answer with a letter in 100 % of rows under P0).
* Every item is scored under all K cyclic rotations of its option order (3,974 rows per model). Accuracy is the mean
  over rotations within an item, then the mean over items, so every item has weight 1 and the gold letter is uniform
  over positions. The unrotated baseline (rotation 0) is reported alongside.

## Input conditions

`B` = the plain prompt with the real audio; `B_S` = the same prompt with equal-length digital silence; `B_M` = with a
mismatched audio clip. Experiment 4 adds question-first (`F`, `FQ`, `RQ`, `FN`) and re-listen (`L`, `RR`, `LN`, `LS`,
`LM`) templates and `B_dup`, a numeric control that re-encodes B as a two-segment batch. See `GLOSSARY.md`.

## Uncertainty and multiplicity

* 95 % intervals: 10,000-sample paired bootstrap, resampling audio files (clusters), on the item-level accuracy
  difference against the pre-specified baseline.
* p-values: cluster sign-flip test on the paired differences.
* Each round pre-registers its main comparisons and applies Holm's correction across them (12 in experiment 5,
  21 = 7 methods x 3 models in experiment 6). Everything else is labelled exploratory.

## Controls every intervention must pass

1. **Silence control.** Run the identical intervention on `B_S`. A gain that appears on silence too is not acoustic.
2. **Label-free letter-prior debias.** Estimate a per-letter bias from the model's own predictions on silence (no
   labels), subtract it, re-score. A gain that disappears was letter-prior correction. A 20-item estimate of the
   prior is reported next to the full estimate.
3. **Silence-wrong subset.** Items the silence input gets wrong at rotation 0 (153 / 265 / 228 items for
   Omni-3B / Q2A / Voxtral; 65 / 34 / 50 stable across rotations). A real acoustic gain must be positive here.
4. **Equal-budget baselines.** Anything that costs k forward passes is compared with the best k-pass baseline that
   uses no labels: `perm3_B` (average letter logits over three option rotations), `perm_agg_B` (all K rotations),
   `cd_B` (= `2 z_B - z_{B_S}`, the contrastive-decoding form of AAD), `debias_B`, `avg_BL`, `pool_vote`.
5. **Numeric control.** Where a template changes the batch shape (`B_dup`), the difference between two encodings of
   the same input is measured and subtracted.

## Decision rule (experiment 6)

A method "replicates under control" only if, after the debias, it still beats `B`; it is positive on the
silence-wrong subset; the silence control shows no equal gain; and at equal or lower cost it is not beaten by
`perm3_B`. Hyper-parameters are taken from the papers; where a paper leaves one open, `config.json` documents
"our_reading". No hyper-parameter is chosen on labels.

## Pre-registration

Config, protocol, rule and tests are committed before any result (`results/CODE_VERSION_PREREG.txt`). Each round
states a stop rule; when it is hit the round ends with a `DECISION.md` and no further template or hyper-parameter
search.
