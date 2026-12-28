# 3. Error anatomy: "not heard" or "heard but unused"? (TFO-02)

Dates: 2026-12-21 to 12-22. Models: Qwen2-Audio-7B-Instruct, Qwen2.5-Omni-3B, Voxtral-Mini-3B. Config and
pipeline committed before results (`8f66bbb`); diagnostic round, no intervention proposed.

## Question

Experiments 1 and 2 showed that decoder-side steering does not help. Are the errors that remain cases where the
encoder/adapter never extracted the needed information ("not heard"), or cases where the information is in the audio
tokens but the decoder does not use it ("heard but unused")? And is there any single-pass, label-free gain left?

## Design

* **Five-way partition** of items by correctness under real audio, silence and mismatched audio: text-solvable and
  kept, audio-corrected, audio-broken, ignored-audio (wrong with audio, same answer as with silence), misheard.
* **Representation flow** (`cache_flow.py`, `analyse_flow.py`): per layer, how far the real-audio pass moves the
  hidden states inside the audio span and at the answer position, relative to the silence pass; ignored-audio vs
  audio-corrected groups; attention from the answer position to the audio span.
* **Caption then answer** (`chain_*.sh`, `tfo2/models.py`): the model describes the audio (question-agnostic and
  question-aware), then answers from the caption without audio; compared with end-to-end and text-only answering,
  overall and per group, across models (caption from one model, answering by another).
* **Label-free silence-prior debias** (`debias.py`): per-letter bias from the model's own silence predictions,
  full and 20-item estimates; rotation aggregation; rotation consistency.
* **Audio-required subset and label check** (`subset_labels.py`): items all three models get wrong on silence; local
  test-mini vs official MMAU metadata (v05.15.25).

## Result

| | Qwen2-Audio | Omni-3B | Voxtral |
|---|---|---|---|
| Ignored-audio items (n) | 266 | 147 | 234 |
| Audio-span displacement, ignored vs corrected | 0.61 vs 0.62 | 0.60 vs 0.67 | 0.60 vs 0.63 |
| Answer-position displacement, ignored vs corrected | 0.18 vs 0.37 | 0.19 vs 0.40 | 0.19 vs 0.40 |
| End-to-end / text-only / caption->answer (no question) | 65.2 / 41.4 / 55.4 | 73.8 / 50.9 / 64.7 | 60.0 / 42.1 / 55.9 |
| Debias, single pass, no labels (Delta pp) | +2.18 [+1.44, +2.92] | -0.07 [-0.45, +0.29] | +0.42 [-0.35, +1.20] |
| 4-rotation aggregation (K passes) | +6.14 | +1.21 | +2.95 |
| Accuracy on the 267 "must listen" items | 49.6 | 53.3 | 37.7 |

* For ignored-audio items the audio span moves as much as for corrected items, but the answer position moves about
  half as much, and the gap is already present in layers 1-9: the decoder never received usable evidence. This is an
  encoder/adapter feature-extraction floor, not a readout problem.
* Captioning first loses 4-10 pp overall and barely changes the ignored group (31.7 vs 29.4 on Q2A).
* The only single-pass label-free gain is the silence-prior debias on Qwen2-Audio, +2.18 pp; it is zero on Omni-3B.
* Local data match the official metadata on all 1,000 items; only 6 items are answered identically wrong by all three
  models under all rotations, so label noise does not explain the floor.

Documents: `SUMMARY.md` (Chinese), `REPORT.html`, `PAPER_DRAFT.md` (early draft of this section).

## Files

`config.json`; package `tfo2/` (`common.py`, `models.py`); `cache_flow.py`, `analyse_flow.py`, `caption.py`, `answer_text.py`, `analyse_caption.py`, `debias.py`,
`subset_labels.py`, `smoke.py`, `chain_A.sh` / `chain_B.sh` / `chain_C.sh` (caption and text-answer runs),
`report_figs.py`, `report.py`; `results/` (flow, caption, text-answer `.npz`, debias and subset JSON), `figs/`.

## Reproduce

Chains A-C need a GPU (captions and text answering); analyses are CPU. Paths assume
`/home/zixiongsu/steering/TFO-02`; reads `../02_intermediate_layer_lens/results/{items,pairing_<tag>}.json`.
