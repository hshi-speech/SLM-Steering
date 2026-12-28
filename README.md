# SLM-Steering

**Where do training-free "audio steering" gains on large audio-language models come from?**
A diagnostic study on MMAU test-mini (1,000 items), December 2026.

Short answer: on multiple-choice audio QA the gains reported for training-free activation steering,
contrastive decoding and their relatives come from two mechanisms that have nothing to do with audio,
correction of the option-letter prior and generic contrastive decoding. Under three controls (rotate the
option order, remove the letter prior without labels, run the same pipeline on silence) no intervention
beats the cheapest equal-budget baseline, averaging the model over three option rotations. The errors that
remain are an encoder/adapter feature-extraction floor that nothing on the decoder side can repair.

## Start here

| | Directory | Question | Answer |
|---|---|---|---|
| 1 | [`experiments/01_audio_silence_steering`](experiments/01_audio_silence_steering) | Does audio-minus-silence steering (arXiv 2603.06854) replicate on five LALMs, and where do its gains come from? | Head localisation replicates, the gain does not; what gain there is equals a letter-prior correction. Attention boosting, in-span steering and contrastive decoding are null once controlled. |
| 2 | [`experiments/02_intermediate_layer_lens`](experiments/02_intermediate_layer_lens) | When the model is wrong, do intermediate layers already "know" the answer, and can a frozen rule read it out? | No. The rule loses 1.0 to 5.7 pp on all three models; intermediate-layer support for the gold option is barely above chance. |
| 3 | [`experiments/03_error_anatomy`](experiments/03_error_anatomy) | Are the remaining errors "not heard" (encoder) or "heard but unused" (decoder)? | Not heard: ignored-audio items move the audio span as much as corrected items, but the answer position never moves; captioning first does not help. |
| 4 | [`experiments/04_question_first_listening`](experiments/04_question_first_listening) | Does knowing the question before listening, or re-listening with the question, extract better evidence? | No. All 14 templates are null; Voxtral's +2.3 pp from re-listening equals plain audio repetition. |
| 5 | [`experiments/05_acoustic_verification_rule`](experiments/05_acoustic_verification_rule) | Can a frozen, label-free acoustic-evidence check decide between two readings of the same item? | No. The rule never beats its own no-signal ablation; the signal is mostly the letter prior again. Three-rotation averaging beats everything. |
| 6 | [`experiments/06_published_methods_replication`](experiments/06_published_methods_replication) | Do seven published training-free methods (MATA, AAD, TCD, VTI-audio, attention-guided crop, encoder-sink neutralisation, prompt-program voting) survive the same controls? | 0 of 21 pre-registered comparisons pass on Qwen2.5-Omni-3B, Qwen2-Audio-7B-Instruct and Voxtral-Mini-3B. Encoder sinks exist in all three models and are inert. |
| | [`paper/`](paper) | LaTeX compendium of every table with analysis (`main.pdf`, 55 pages) | |
| | [`docs/`](docs) | [Experiment map](docs/EXPERIMENT_MAP.md) (internal code names, dates, dependencies), [protocol](docs/PROTOCOL.md), [glossary](docs/GLOSSARY.md), Chinese summaries | |

Each experiment directory has a `README.md` with the same sections: question, design, result, files,
how to reproduce, what it depends on. Experiments 2 to 6 were pre-registered: config, protocol and tests were
committed before any result, and `results/CODE_VERSION_PREREG.txt` records that commit.

## Findings in numbers

Models: Qwen2-Audio-7B-Instruct (Q2A), R1-AQA, Qwen2.5-Omni-7B, Qwen2.5-Omni-3B (Omni-3B), Voxtral-Mini-3B
(Voxtral). Experiments 2 to 6 use Omni-3B, Q2A and Voxtral. Numbers are accuracy in percentage points on MMAU test-mini.

1. **Replication.** Baseline / silence-only / paper method (5-fold CV): Q2A 62.9 / 35.8 / 64.8; R1-AQA 65.7 / 39.3 / 65.4;
   Omni-7B 74.7 / 54.6 / 73.9; Omni-3B 73.6 / 52.2 / 75.1; Voxtral 63.7 / 47.7 / 63.6. Twenty random head sets score the same
   as the specialist heads (64.5 +- 0.5 on Q2A), although the specialist heads do have the higher listening AUC (0.73 vs 0.55).
2. **The delta is the letter prior.** MMAU gold letters are A/B/C/D = 395/271/208/126; silence pushes Q2A from 201 to 79 "A" answers.
   An 8-parameter letter calibration gains +6.9 on Q2A; after it, steering adds at most +0.8 on any model. After option rotation the
   Q2A gain falls from +1.9 to +0.5.
3. **Nothing is left unread.** A gold-letter probe on the final residual beats the model by +7.0 / +2.8 / +1.0 / +1.0 / +2.5, but a
   probe on the model's own letter logits recovers the same on four of five models.
4. **Designs after the audit** (attention boost, in-span steering, contrastive decoding incl. audio-POPE): all null on rotated Q2A.
5. **Intermediate-layer lens rule:** -1.04 / -2.06 / -5.68 (Q2A / Omni-3B / Voxtral); only 23 to 26 % of its changes are corrections.
6. **Error anatomy:** ignored-audio vs audio-corrected items, final-position displacement 0.18 vs 0.37 (Q2A), 0.19 vs 0.40 (Omni-3B,
   Voxtral); caption-then-answer loses 4 to 10 pp; the label-free silence-prior debias helps only Q2A (+2.18 [+1.44, +2.92]).
7. **Question-first / re-listen templates:** FQ-B -0.51 / -0.02 / +0.04; L-B -0.31 / +0.44 / +2.28, but audio repetition alone gives
   Voxtral +2.43.
8. **Acoustic-verification rule:** the acoustic signal's AUROC on disagreement rows is 0.56 / 0.68 / 0.62 against 0.53 / 0.76 / 0.56 for a
   letter-prior-only signal; the frozen rule never beats its no-signal ablation.
9. **Published methods** (Omni-3B / Q2A / Voxtral, vs baseline 73.81 / 65.13 / 59.75): MATA -0.09 / +0.15 / +0.47; AAD +0.63 / +1.65 / +0.41;
   TCD +0.24 / +0.82 / +0.70; VTI-audio -20.99 / -23.36 / -1.77; crop -1.17 / -1.94 / +1.88; sink neutralisation 0 rows changed;
   prompt vote +0.17 / +0.09 / -0.04. Three-rotation averaging: +0.80 / +4.89 / +2.49.

## Repository layout

```
experiments/
  01_audio_silence_steering/        code/ (all scripts of rounds 0-3) + results/{replication,controls,audit,designs}/
  02_intermediate_layer_lens/       formerly TFO-01
  03_error_anatomy/                 formerly TFO-02
  04_question_first_listening/      formerly TFO-03
  05_acoustic_verification_rule/    formerly TFO-04
  06_published_methods_replication/ formerly TFO-05
paper/                              main.tex, sections/, figs/, gen_tables.py, main.pdf
docs/                               EXPERIMENT_MAP.md, PROTOCOL.md, GLOSSARY.md, SUMMARY_zh.md, STEERING_BRIEF_zh.md
requirements.txt                    key pins (requirements-freeze.txt: exact environment)
```

Inside experiments 2 to 6 the layout is uniform: `README.md`, `protocol.md` or the README's protocol section,
`config.json`, a small package (`tfo*/`), top-level pipeline scripts, `tests/`, `results/` (scores and `.jsonl`
predictions), `figs/`, `REPORT.html` (self-contained, figures embedded), `SUMMARY.md`, and `DECISION.md` where a
decision rule was pre-registered. Reports and summaries are written in Chinese; code, configs, READMEs and the paper
are in English.

## Data and models

MMAU test-mini as a Hugging Face `datasets` parquet (`context` audio, `instruction`, `choices`, `answer`,
`other_attributes`; 1,000 rows, 904 audio files), expected at `data/mmau/test_mini.parquet`. Experiment 3 verified
that ids, questions, options and answers match the official MMAU metadata (v05.15.25). Audio and parquet are not
redistributed. Checkpoints: Qwen/Qwen2-Audio-7B-Instruct, mispeech/r1-aqa, Qwen/Qwen2.5-Omni-7B and -3B (Thinker only),
mistralai/Voxtral-Mini-3B-2507.

## Reproducing

```bash
uv venv .venv --python 3.12 && uv pip install -r requirements.txt --python .venv/bin/python
# experiment 1 (GPU): see experiments/01_audio_silence_steering/README.md for the script order
# experiments 2-6: each directory has ./run_all.sh and tests
cd experiments/0X_... && ./run_all.sh && ../../.venv/bin/python -m pytest -q tests
cd paper && python gen_tables.py && tectonic main.tex
```

The scripts were run in place at `/home/zixiongsu/steering` with the per-round directories named `TFO-01` to
`TFO-05`, and many hard-code that root; `docs/EXPERIMENT_MAP.md` gives the name mapping. Model caches (about 26 GB)
are not included; every score, prediction file and figure derived from them is.

## History and attribution

Experiments 2 to 6 were imported from their per-round repositories with `git subtree`, so their commit hashes,
including the pre-registration commits, are unchanged; the directories were then renamed. A round's own history is the second parent of its import commit: `git log 5c35c48^2` (experiment 2), `f20741b^2` (3), `38df54d^2` (4), `5e082b5^2` (5), `4954cf5^2` (6).
Placeholder author identities are mapped in `.mailmap`. Three commits of experiment 6 were re-authored on import
(5b211ed -> a33b13d, 14fad24 -> 2ce2a8f, 7c25a5b -> e06241f; identical trees) and its documents cite the new hashes.

## Status

Diagnostic paper in preparation (`paper/main.pdf`). Open: a second benchmark (full MMAU, MMAU-Pro or MMAR), a model
outside the Qwen family beyond Voxtral, a frame-level token audit, English figure labels, bibliography verification.
No license has been chosen yet.

---

### 中文简述

这是一项**诊断性研究**：从 arXiv 2603.06854 的 audio−silence 激活 steering 在五个 LALM 上的受控复现出发，经信息审计、
选项旋转/字母校准/提示对照、三种后审计设计（实验 1），到五轮预注册实验（实验 2–6）：中间层 lens 纠错、错误解剖、问题前置与重听、
声学证据核验规则、七种已发表免训练方法的受控复现。结论：在 MMAU 这类选择题上，免训练 steering / 对比解码报告的增益来自
字母位置先验的修正与一般性对比解码；去掉这两项后没有任何干预胜过"三次选项旋转取平均"。剩余错误是编码器/适配器的特征提取下限。
每个实验目录的 `README.md` 用同一结构说明问题、设计、结果、文件和复现方法；`docs/SUMMARY_zh.md` 与 `docs/STEERING_BRIEF_zh.md`
是中文总结。
