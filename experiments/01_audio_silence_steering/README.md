# 1. Audio-minus-silence steering: replication, audit, controls, designs

Dates: 2026-12-18 to 12-21. Models: Qwen2-Audio-7B-Instruct, R1-AQA, Qwen2.5-Omni-7B, Qwen2.5-Omni-3B,
Voxtral-Mini-3B. Not pre-registered (exploratory first round).

## Question

arXiv 2603.06854 ("Are audio-language models listening?") locates "specialist" attention heads by their audio
attention, takes the residual difference between a real-audio pass and an equal-length silence pass at the layers
of those heads, and adds it to the final-layer residual. It reports +8.05 pp on Qwen2-Audio and +4.90 pp on
R1-AQA on MMAU. Does this replicate, and if any gain survives, what is it made of?

## Design

Four parts, all offline on cached final-position residuals, letter logits and per-head audio-attention mass
(`cache_multi.py`, four input conditions: audio, zero silence, white noise at -40 dBFS, time-reversed audio).

1. **Replication** (`results/replication/`). Paper method with heads, layer set and strength beta chosen by 5-fold CV;
   20 random head sets; best single layer; oracle variants; McNemar tests against the baseline.
2. **Information audit** (`results/audit/`). Ridge probes with nested CV: gold-letter probe on the final residual per
   layer (readout gap) vs. an 8-parameter probe on the model's own letter logits; question-free content probes on the
   audio tokens; variance decomposition of the audio-minus-silence delta; error taxonomy.
3. **Controls** (`results/controls/`). Option order rotated per item (gold letter uniform); letter calibration before
   and after steering over a beta grid; three alternative prompt regimes P1-P3 (Q2A, R1-AQA).
4. **Designs A/B/C** (`results/designs/`, rotated Qwen2-Audio). A: pre-softmax attention bias toward the audio span on
   specialist / random / all heads. B: steering inside the audio span at an intermediate layer. C: contrastive decoding
   audio vs. silence on letter MCQ, on an audio-POPE yes/no task built from MMAU, and on open generation.

## Result

| Model | Baseline | Silence only | Paper method (CV) | McNemar p | 20 random head sets | Listening AUC (random) |
|---|---|---|---|---|---|---|
| Qwen2-Audio-7B-Instruct | 62.9 | 35.8 | 64.8 (+1.9) | 0.034 | 64.5 +- 0.5 | 0.73 (0.55) |
| R1-AQA | 65.7 | 39.3 | 65.4 (-0.3) | 0.77 | 65.3 +- 0.2 | 0.76 (0.59) |
| Qwen2.5-Omni-7B | 74.7 | 54.6 | 73.9 (-0.8) | 0.24 | 74.1 +- 0.3 | 0.67 (0.58) |
| Qwen2.5-Omni-3B | 73.6 | 52.2 | 75.1 (+1.5) | 0.096 | 74.1 +- 0.5 | 0.78 (0.59) |
| Voxtral-Mini-3B | 63.7 | 47.7 | 63.6 (-0.1) | 1.0 | 63.4 +- 0.3 | 0.69 (0.62) |

* Localisation replicates (specialist heads have higher listening AUC than random heads and the same layer set);
  the gain does not: no (layer, beta) oracle exceeds +1.5 pp, and random head sets match the specialist heads.
* The delta's variance is dataset identity (33-50 % in early layers), task domain (14-25 %), log-duration (5-10 %);
  the gold letter explains 1-2 % early and 2.5-8 % late. Its useful part is "move back toward A": a single oracle
  A-bias gains +5.6 on Q2A, CV calibration +6.9; after calibration steering adds at most +0.8 on any model.
* A gold-letter probe on the final residual beats the model by +7.0 / +2.8 / +1.0 / +1.0 / +2.5, but a probe on the
  letter logits recovers the same on four of five models (Voxtral: +2.4 left, p = 0.034). Of the probe's 147 fixes on
  Q2A, 115 are also fixed by a text-only probe; 23 need the audio delta.
* Under rotation the Q2A gain falls from +1.9 to +0.5; under P1-P3 the sign of the gain tracks the letter prior of the
  regime, i.e. the method behaves as letter-prior correction or as generic contrastive decoding, never as a
  head-specific audio effect.
* Designs A, B and C: null after rotation and calibration (A/spec20 -0.3, gated +0.8 n.s.; B null; C: CD never beats a
  calibrated yes/no threshold on audio-POPE).

Documents: `results/replication/README.md` (replication table and method), `results/audit/AUDIT.md`,
`results/controls/ANALYSIS.md` (controls and prompt regimes), `results/designs/DESIGNS.md`,
`results/controls/report.html` (Chinese report with figures). Chinese summary: `../../docs/SUMMARY_zh.md`.

## Files

| Step | Scripts (`code/`) | Outputs |
|---|---|---|
| Cache four-condition final-position states, letter logits, head attention | `cache_multi.py` (`mmau_cache.py` is the first Omni-7B-only version), `run_all.sh`; rotated and P1-P3 caches: `run_step1.sh`, `run_step1_tail.sh` | `cache/mmau_<tag>.pt` (not committed) |
| Replication analysis | `analyze.py`, `headlm.py`, `compare.py`, `subcat.py` | `results/replication/analysis_<tag>.json` |
| Controls: calibration vs steering, figures, document | `calib_steer.py`, `run_step1_post.sh`, `figs.py`, `step1_doc.py`, `make_report.py` | `results/controls/analysis_<tag>_{rot,P1,P2,P3}.json`, `calib_steer_*.json`, `ANALYSIS.md`, `figs/`, `report.html` |
| Audio-token caches | `cache_tokens.py`, `run_tokens.sh` | `cache/tok_<tag>.pt` (not committed) |
| Information audit | `audit_readout.py`, `audit_content.py`, `audit_content_ctrl.py`, `audit_delta.py`, `audit_gap_decomp.py`, `audit_compare.py`, `audit_doc.py`, `probes.py`, `embed_options.py`, `run_audit_*.sh` | `results/audit/audit_*.json`, `AUDIT.md` |
| Designs A and B | `intervene.py`, `eval_interv.py`, `run_interv.sh` | `results/designs/eval_interv_{A,B}.json` |
| Design C | `cd_open.py`, `eval_cd.py`, `run_cd.sh` | `results/designs/cd_pope.json`, `cd_gen.json`, `eval_cd.json` |
| Designs document | `designs_doc.py` | `results/designs/DESIGNS.md` |

`analysis.json` and `smoke_analysis.json` in `results/replication/` are the first Omni-7B run and a 6-item smoke test.

## Reproduce

Scripts hard-code the project root `/home/zixiongsu/steering`, the interpreter `.venv/bin/python` and write to a flat
`results/` directory (sorted into sub-folders here). Order: `run_all.sh`, `run_step1.sh`, `run_step1_post.sh`,
`run_tokens.sh`, `run_audit_readout.sh`, `run_audit_content.sh`, `run_audit_delta.sh`, `run_interv.sh`, `run_cd.sh`.
Caching needs a GPU (about 0.6-1 GB of cache per model and condition set); all analyses are CPU.

## Depends on / used by

Reads `data/mmau/test_mini.parquet`. Its caches are read by experiment 2's readout check (`verify_readout.py`).
