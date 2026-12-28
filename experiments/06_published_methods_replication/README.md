# 6. Controlled replication of seven published training-free methods (TFO-05)

Dates: 2026-12-22 to 12-23. Models: Qwen2.5-Omni-3B, Qwen2-Audio-7B-Instruct, Voxtral-Mini-3B. Pre-registered
(commit `27511f0`, `protocol.md`, `config.json`); final code `2ce2a8f`, post-hoc additions `e06241f`.

## Question

Do training-free interventions from the literature survive the controls of this project (option rotation,
label-free letter-prior debias, silence control, silence-wrong subset, equal-budget baseline)? Each method is run
with the hyper-parameters its paper gives; where a paper leaves a choice open, `config.json` records "our_reading".

## Methods and main variants

| Method | What it does | Main variant | Implementation |
|---|---|---|---|
| MATA | Re-weights attention toward audio tokens in middle layers | alpha = 0.1, layers mapped proportionally from the paper's 10-20 of 28 | `tfo5/interventions.py` (`mata_attention_forward`, `install_mata`); `tests/test_mata_equiv.py` |
| AAD | Audio-aware decoding: logit contrast with the silent input, `(1+a) z_B - a z_{B_S}` | alpha = 1.0 (offline from B and B_S) | `score.py` |
| TCD | Temporal contrastive decoding against a time-blurred "slow" audio, gated | paper defaults (adaptive window, lambda, gate, positive difference) | `tfo5/audio_ops.py` `blur`, `prepare.py`, `run_variants.py` |
| VTI-audio | Steers encoder latents toward the mean clean-minus-masked direction | all encoder layers, alpha 0.5, mask ratio 0.75 | `vti_calib.py`, `tfo5/interventions.py` `EncoderAdd`, `audio_ops.py` `mask_segments` |
| Attention-guided crop | Re-encodes the most-attended window as a second segment (`XC`) | relative saliency window | `prepare.py`, `audio_ops.py` `crop` |
| Sink neutralisation | Replaces high-norm audio tokens at the LLM input by the mean (post hoc: at encoder sites) | pre-registered LLM-input site | `interventions.py` `neutralize_frames`, `EncoderNeutralize`, `InputEmbedHook`; `tests/test_neutralize.py` |
| Prompt-program vote | Majority vote over five prompt programs | vote5 (acoustic, counterfactual, elimination, P3, default) | `run_variants.py` |

33 variants per model in total (`results/score_<tag>.json`); 21 main comparisons (7 x 3) under Holm.

## Decision rule

Replicates under control only if, after the debias, the method still beats B; is positive on the silence-wrong
subset; shows no equal gain on the silence control; and is not beaten by `perm3_B` at equal or lower cost.

## Result: 0 of 21

| Delta pp vs B | Omni-3B (B 73.81) | Qwen2-Audio (B 65.13) | Voxtral (B 59.75) |
|---|---|---|---|
| MATA | -0.09 | +0.15 | +0.47 (silence control +0.35) |
| AAD alpha 1 | +0.63 | +1.65 (Holm 0.011; debiased +0.30) | +0.41 |
| TCD | +0.24 | +0.82 (Holm 0.16; debiased +0.61) | +0.70 (Holm 0.037; debiased +0.51) |
| VTI-audio | -20.99 | -23.36 | -1.77 |
| Crop XC | -1.17 | -1.94 (Holm 0.011, negative) | +1.88 (= audio repetition; debiased +1.20 n.s.) |
| Sink neutralisation | 0 rows affected | 0 | 0 |
| Prompt vote (5) | +0.17 | +0.09 | -0.04 |
| `perm3_B` (equal budget) | **+0.80** | **+4.89** | **+2.49** |

* AAD on Qwen2-Audio is the letter prior: +1.65 becomes +0.30 after the debias, and `cd_B` is the same formula.
* TCD's slow path alone scores like the silence input (54.0 / 46.0 / 46.9 vs 52.5 / 42.8 / 45.5), so TCD is a gated AAD;
  the gate correlates about 0.05 with correctness on Omni-3B.
* VTI-audio destroys the encoder output at the paper's strength; at alpha 0.1 it is -0.28 / -1.33 / -0.14.
* The pre-registered sink site (LLM input) has no outlier tokens, so the method changes nothing. Post hoc, the encoder
  itself does have sink frames (they emerge at layer 21 of 32 in all three models; last-layer max/median norm
  19.0 / 29.7 / 74.7; 96-100 % of rows); neutralising them changes +0.07 / 0.00 / +0.03 (last layer) or hurts
  (-0.24 / -0.55 / -0.85, all layers).
* Every method is beaten by averaging the model over three option rotations.

Documents: `DECISION.md`, `SUMMARY.md` (Chinese), `REPORT.html`, `protocol.md`; `results/holm.json`;
figures `figs/f1_delta.png` (forest), `f2_debias.png`, `f3_subset.png`, `f4_cost.png`, `f5_enc_sink.png`.

## Files

`config.json`; package `tfo5/` (`audio_ops.py`, `common.py`, `interventions.py`); `prepare.py` (attention windows,
adaptive blur, sink statistics), `vti_calib.py`, `run_variants.py`, `run_chain.sh`, `run_posthoc.sh`, `score.py`,
`report_figs.py`, `report.py`; `tests/`; `results/` (`score_<tag>.json`, `prep_<tag>.json`, `vti_calib_*.json`,
`manifest.json`, `holm.json`). Per-row variant predictions (`cache/var_*.npz`, 167 MB) are not committed.

## Reproduce

`./run_chain.sh` (GPU; three models) then `./run_posthoc.sh`, `score.py`, `report_figs.py`, `report.py`;
`../../.venv/bin/python -m pytest -q tests`. Reads items and pairing from experiment 2 and the B / B_S condition
caches of experiment 4.
