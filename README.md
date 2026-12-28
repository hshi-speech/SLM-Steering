# SLM-Steering: where do training-free "audio steering" gains come from?

A diagnostic study of training-free interventions for large audio-language models (LALMs) on
**MMAU test-mini** (1,000 items). It starts from a controlled replication of audio-minus-silence
activation steering (arXiv 2603.06854) on five models and ends with a controlled replication of
seven published training-free methods on three models. Every round is documented with its code,
cached predictions, scores, figures and an HTML report; the LaTeX compendium in `paper/` collects
all tables with analysis.

**Claim.** On MMAU-style multiple-choice tasks, the gains reported for training-free audio
steering and contrastive decoding are explained by two generic mechanisms that have nothing to do
with audio: correction of the option-letter prior, and generic contrastive decoding. Once option
order is rotated, letter priors are removed with a label-free debias, and the silence input is run
as a control, no intervention beats the cheapest equal-budget baseline (averaging the model over
three option rotations), on any of the models tested.

## Headline findings

| # | Finding | Where |
|---|---|---|
| 1 | Head localisation replicates (specialist heads have higher listening AUC than random heads, same layer set); the steering gain does not: CV gain is at most +1.9 pp on one model and indistinguishable from random head sets on all five. | `replication/results/README.md`, `ANALYSIS.md` |
| 2 | The audio-minus-silence delta at the final position is mostly dataset identity, task domain and duration; the gold letter explains 1-8 % of its variance. Its useful component is "move back toward A": an 8-parameter letter calibration gains +6.9 pp on Qwen2-Audio, after which steering adds at most +0.8 pp anywhere. | `replication/results/AUDIT.md` |
| 3 | A gold-letter probe on the final residual beats the model by +1 to +7 pp, but a probe on the model's own letter logits recovers the same amount on four of five models: there is no unread audio information at the readout. | `AUDIT.md`, `paper/sections/04_audit.tex` |
| 4 | Attention boosting, in-span steering and contrastive decoding (incl. an audio-POPE yes/no task) are all null after rotation and calibration. | `replication/results/DESIGNS.md` |
| 5 | The errors that remain are an upstream feature-extraction floor: "ignored-audio" items move the audio-span representation as much as corrected items do but the final position barely moves; captioning then answering from the caption loses 4-10 pp; the model cannot repair what the encoder did not extract. | `TFO-02/SUMMARY.md` |
| 6 | Question-first / re-listen prompt templates, an intermediate-layer letter lens, and an offline acoustic-verification rule are all null or negative; Voxtral's +2.3 pp from a re-listen template equals plain audio repetition. | `TFO-01/`, `TFO-03/`, `TFO-04/` |
| 7 | Controlled replication of MATA, AAD, TCD, VTI-audio, attention-guided crop, encoder-sink neutralisation and prompt-program voting on Qwen2.5-Omni-3B, Qwen2-Audio-7B-Instruct and Voxtral-Mini-3B: 0 of 21 pre-registered comparisons pass. Encoder "sink" frames emerge at layer 21/32 in all three models but are inert. The 3-rotation average baseline wins everywhere (+0.80 / +4.89 / +2.49 pp). | `TFO-05/DECISION.md`, `TFO-05/REPORT.html` |

## Repository layout

```
replication/      rounds 0-3: replication, information audit, rotation/calibration/prompt controls, three designs
  *.py, run_*.sh  caching (cache_multi.py, cache_tokens.py), analysis (analyze.py, calib_steer.py, audit_*.py,
                  intervene.py, cd_open.py, eval_*.py), document generators (step1_doc.py, audit_doc.py, designs_doc.py)
  results/        analysis_*.json, calib_steer_*.json, audit_*.json, eval_*.json, cd_*.json, figs/, report.html,
                  README.md (replication table), ANALYSIS.md (controls), AUDIT.md (audit), DESIGNS.md (designs),
                  SUMMARY.md and STEERING_BRIEF.md (Chinese summaries)
TFO-01/           intermediate-layer letter-lens correction rule (pre-registered; negative)
TFO-02/           upstream diagnostics: representation flow, caption->answer, label-free debias, audio-required subset
TFO-03/           "knowing what to listen for": question-first / re-listen templates (14 conditions x 3 models)
TFO-04/           offline acoustic-evidence verification rule; equal-budget baselines (perm3_B, debias, ...)
TFO-05/           controlled replication of seven published training-free methods (33 variants x 3 models)
paper/            LaTeX compendium of every round (main.tex, sections/, figs/, gen_tables.py, built main.pdf)
requirements.txt  key package pins; requirements-freeze.txt is the exact environment
```

Each `TFO-0x/` directory is self-contained: `README.md` or `protocol.md` (pre-registration),
`config.json`, a small package (`tfo*/`), `tests/`, `results/` (scores, predictions as `.jsonl`,
`CODE_VERSION_PREREG.txt`), `figs/`, `REPORT.html`, `SUMMARY.md` and, where a decision rule was
pre-registered, `DECISION.md`. Reports and summaries are in Chinese; code, configs and the paper are in English.

## Rounds

| Round | Question | Models | Main result | Report |
|---|---|---|---|---|
| 0 Replication (Dec 18) | Does audio-minus-silence steering on specialist heads improve MMAU? | 5 | Localisation yes, gain no: paper method (CV) +1.9 / -0.3 / -0.8 / +1.5 / -0.1 pp; 20 random head sets score the same | `replication/results/README.md` |
| 1 Information audit | What is in the delta, is anything unread at the readout? | 5 | Delta = dataset/domain/duration + letter prior; readout gap = calibration | `replication/results/AUDIT.md` |
| 2 Controls | Does any gain survive option rotation, letter calibration, other prompt regimes (P1-P3)? | 5 (+ 4 regimes) | No; gains are letter-prior correction or generic contrastive decoding depending on regime | `replication/results/ANALYSIS.md` |
| 3 Designs A/B/C | Attention boost, in-span steering, contrastive decoding (letter MCQ and audio-POPE) | Qwen2-Audio | All null | `replication/results/DESIGNS.md` |
| TFO-01 (Dec 21) | Can an intermediate-layer letter lens recover acoustic evidence when the model is wrong? | 3 | Negative on all three (-1.0 to -5.7 pp); stop rule hit | `TFO-01/SUMMARY.md` |
| TFO-02 (Dec 22) | Are remaining errors "not heard" or "heard but unused"? | 3 | Encoder/adapter floor; label-free debias +2.2 pp on Qwen2-Audio only | `TFO-02/SUMMARY.md` |
| TFO-03 (Dec 22) | Does knowing the question before listening help? | 3 | All null; Voxtral +2.3 = audio repetition +2.4 | `TFO-03/SUMMARY.md` |
| TFO-04 (Dec 22) | Can a frozen, label-free acoustic-verification rule net-correct disagreements? | 3 | Rule <= its no-signal ablation; 3-rotation averaging beats everything | `TFO-04/DECISION.md` |
| TFO-05 (Dec 22-23) | Do published training-free methods survive the same controls? | 3 | 0 / 21; encoder sinks at layer 21 in all models, inert | `TFO-05/DECISION.md` |

TFO-05 main variants (pp vs the unrotated-equivalent baseline B, Omni-3B / Qwen2-Audio / Voxtral;
B = 73.81 / 65.13 / 59.75): MATA -0.09 / +0.15 / +0.47; AAD +0.63 / +1.65 / +0.41; TCD +0.24 / +0.82 / +0.70;
VTI-audio -20.99 / -23.36 / -1.77; crop -1.17 / -1.94 / +1.88; sink neutralisation 0 rows affected;
prompt-program vote +0.17 / +0.09 / -0.04; equal-budget 3-rotation average +0.80 / +4.89 / +2.49.
The only Holm-significant positive result (TCD on Voxtral, +0.70) falls to +0.51 after the label-free debias,
and its slow path alone scores like the silence input.

## Models and data

| Tag | Checkpoint | Family |
|---|---|---|
| `q2a_instruct` | Qwen/Qwen2-Audio-7B-Instruct | qwen2audio |
| `r1aqa` | mispeech/r1-aqa | qwen2audio |
| `qwen25omni` / `omni7b` | Qwen/Qwen2.5-Omni-7B (Thinker only) | qwenomni |
| `omni3b` | Qwen/Qwen2.5-Omni-3B (Thinker only) | qwenomni |
| `voxtral` | mistralai/Voxtral-Mini-3B-2507 | voxtral |

Rounds 0-3 use all five; TFO-01 to TFO-05 use `omni3b`, `q2a_instruct`, `voxtral`.

Data: MMAU test-mini as a Hugging Face `datasets` parquet at `data/mmau/test_mini.parquet` with columns
`context` (audio bytes + path), `instruction`, `choices`, `answer`, `other_attributes` (1,000 rows,
904 distinct audio files). TFO-02 verified that ids, questions, options and answers match the official
MMAU metadata (v05.15.25) exactly. The audio and the parquet are not redistributed here; obtain MMAU
from its official release and place the parquet at that path.

## Protocol (shared by TFO-01 to TFO-05)

* All K cyclic option rotations per item (3,974 rows per model); accuracy is the within-item mean over
  rotations, then the mean over items. Scoring uses first-token option-letter logits.
* Uncertainty: 10,000-sample paired bootstrap clustered on audio md5; cluster sign-flip test;
  Holm correction over the pre-registered main comparisons of each round.
* Controls: silence input (same pipeline on zero audio), mismatched audio, label-free silence-prior
  debias (per-letter bias estimated from the model's own silence predictions, no labels), the
  "silence-wrong" subset (items the silence input gets wrong at rotation 0), and equal-budget baselines
  (`perm3_B` = average over three rotations, `perm_agg_B`, `cd_B`, `debias_B`, `avg_BL`, `pool_vote`).
* Every TFO round has a pre-registered config and protocol committed before any result
  (`results/CODE_VERSION_PREREG.txt` holds the commit hash), unit tests under `tests/`, and a frozen
  decision rule evaluated in `DECISION.md`.

## Reproducing

```bash
uv venv .venv --python 3.12 && uv pip install -r requirements.txt --python .venv/bin/python
# rounds 0-3 (GPU: caches ~1 GB per model/condition set; see run_*.sh for order)
cd replication && ./run_all.sh && ./run_step1.sh && ./run_step1_post.sh && ./run_tokens.sh \
  && ./run_audit_readout.sh && ./run_audit_content.sh && ./run_audit_delta.sh && ./run_interv.sh && ./run_cd.sh
# each TFO round
cd TFO-0x && ./run_all.sh && ../.venv/bin/python -m pytest -q tests
# paper
cd paper && python gen_tables.py && tectonic main.tex
```

Notes:
* Scripts were run in place at `/home/zixiongsu/steering` and many hard-code that root, the
  `.venv/bin/python` interpreter and `cache/` locations. To rerun elsewhere, clone to that path or
  replace the prefix (`grep -rl /home/zixiongsu/steering . | xargs sed -i 's#/home/zixiongsu/steering#/your/path#'`).
* Caches (final-position residuals, letter logits, head attention, per-condition `.npz`) total about
  26 GB and are not included; every number in the reports is reproducible offline from them, and all
  scores, predictions and figures derived from them are committed.
* TFO-04 is CPU-only and reads the TFO-03 and TFO-01 caches; the other rounds need a GPU (wall-clock times are
  recorded in each round's REPORT.html).
* The paper builds with `tectonic` (XeTeX); no system TeX is required.

## History and attribution

The five `TFO-0x` directories were imported with `git subtree add` from the per-round repositories, so
their commit hashes, including the pre-registration commits recorded in `CODE_VERSION_PREREG.txt`,
are unchanged. The per-round repositories were committed under machine-local placeholder identities;
`.mailmap` maps them to the repository owner. Three TFO-05 commits carried a wrong global git identity
and were re-authored on import (5b211ed -> a33b13d, 14fad24 -> 2ce2a8f, 7c25a5b -> e06241f, trees
identical); `TFO-05/DECISION.md`, `SUMMARY.md` and `REPORT.html` cite the new hash.

## Status

Diagnostic paper in preparation (`paper/main.pdf`, 55 pages, all tables with analysis). Open items:
run the replication line on a second benchmark (full MMAU, MMAU-Pro or MMAR), add a non-Qwen-family
model beyond Voxtral, frame-level token audit on frame-labelled data, English versions of the TFO figures,
bibliography verification. No license has been chosen yet.

---

### 中文简述

本仓库是一项**诊断性研究**：从 arXiv 2603.06854 的 audio−silence 激活 steering 在五个 LALM 上的受控复现出发，
经信息审计、选项旋转/字母校准/提示 regime 对照、三种后审计设计、五轮预注册实验（TFO-01 至 TFO-05），
到七种已发表免训练方法在三个模型上的受控复现。结论：在 MMAU 这类选择题上，免训练 steering / 对比解码报告的增益
来自字母位置先验的修正与一般性对比解码，与音频无关；去掉这两项后，没有任何干预胜过"三次选项旋转取平均"这一最便宜的等预算基线。
剩余错误是编码器/适配器的特征提取下限，解码器侧无法修复。各轮结果见各目录的 `SUMMARY.md` / `REPORT.html`，
全部表格与分析见 `paper/main.pdf`。
