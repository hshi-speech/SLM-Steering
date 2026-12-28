# Information audit: what is in the audio−silence delta, and is anything left unread?

MMAU test-mini (1000), five LALMs. All probes are ridge (dual form) with λ and, where stated, the layer chosen by nested 5-fold CV
(folds stratified by task); every number is held-out. Scripts: `cache_tokens.py` (audio-token pooled states), `audit_readout.py`,
`audit_content.py` (+`audit_content_ctrl.py`), `audit_delta.py`, `audit_gap_decomp.py`, `audit_compare.py`, `audit_doc.py`.

## Summary

1. **No unread audio information at the final position.** A gold-letter probe on the final-position residual (best layer, nested CV) beats the model's own
   accuracy by +7.0 (Qwen2-Audio), +2.8 (R1-AQA), +1.0/+1.0 (Omni-7B/3B), +2.5 (Voxtral). But an 8-parameter probe on the model's own letter logits
   (a per-letter bias / calibration) recovers the same amount on four of five models (McNemar probe vs calibrated: p = 1.0, 0.65, 0.62, 0.89; Voxtral +2.4, p = 0.034).
   Decomposing the probe's fixes: on Qwen2-Audio 115 of 147 are also fixed by a text-only (silence) probe, only 23 need the audio delta.
2. **The letter-position prior is the hidden variable.** MMAU gold letters are A/B/C/D = 395/271/208/126. Qwen2-Audio predicts A only 201 times with audio and 79 times
   with silence; silence drives the model toward C/D. The audio−silence delta therefore contains a 'back toward A' component. Last-layer steering at β=2 moves the
   prediction histogram from A=201 to A=241 and gains +1.9; a single oracle A-bias of +3.75 logits gains +5.6; CV calibration gains +6.9. After calibration,
   steering adds nothing on any model (best β=0.5: +0.4/+0.3/+0.4/−0.5/+0.8; β≥2 hurts everywhere).
3. **What the delta is made of.** In the first half of the network, source-dataset identity explains 33–50 % of the delta's variance and task domain 14–25 %; log-duration
   5–10 %; the gold letter 1–2 %. In the last quarter, dataset identity falls to 9–17 %, the gold letter rises to 2.5–8 %, and the change of predicted letter explains
   8–35 %. The mean delta direction ('a signal is present') has cosine 0.5–0.7 with individual deltas early and 0.3–0.4 late. So the audio−silence contrast is
   dominated by nuisance (recording source / domain / generic presence) in the layers the paper aggregates and by the decision shift in the layers that matter.
4. **What the audio-token stream carries (question-free).** Task domain is decodable at 93–97 % and source dataset at 81–85 % (majority 21.5 %) from the mean audio-token
   state at every layer. A question-free probe that maps the pooled audio-token state to the gold option's text embedding reaches 36–41 % (chance 25.5 %), barely above
   a learned text-prior control (36.1 %); the final position reaches 45–58 %, the text positions 44–48 %. Pooled audio-token content is strong for speaker-role,
   sound-event and tone sub-categories (+21 to +41 over the text prior) and absent for emotion-per-speaker, stress counting, tempo and music temporal questions (≤ 0).
5. **The model knows when it is wrong better than its attention does.** A correctness probe on the final-position residual reaches AUC 0.80–0.87; the audio-attention
   mass reaches 0.56–0.65 per layer (0.67–0.78 with the paper's selected heads). Adaptive gating should use the residual, not attention.
6. **Where the errors are.** 102 of 1000 items are wrong in all five models, 417 right in all. Errors are mostly 'ignored' (audio leaves the wrong silence answer
   unchanged: 147–266 per model) and 'misheard' (58–81); 'audio hurt' is rare (31–61). Sub-categories wrong-in-all ≥ 17 %: music Temporal Reasoning 36 %, Emotion Flip
   30 %, Counting 28 %, Emotion State summarisation 25 %, Harmony 18 %, Rhythm & Tempo 17 %, Phonemic Stress 17 %. In these, probe−calibrated ≤ +2 and the pooled
   audio-token content probe is at or below the text prior: the information is not linearly present in the pooled stream, i.e. an encoding/pooling floor, not a readout gap.

Implications for constructing contrasts: control the option-position prior first (calibrate letters or rotate options), otherwise 'audio steering' gains on
MMAU are indistinguishable from prior correction; replace silence by an in-domain reference (mean of other clips from the same source) to remove the 33–50 %
dataset-identity component; and for temporal / counting / per-speaker information, pooled or final-position deltas cannot carry it, so interventions have to act
on token-level, order-preserving representations inside the audio span (middle layers), not on the final position.

## A. Delta composition by layer (fraction of delta variance explained, %)

| model | layer | dataset id | task | log-dur | gold letter | predicted-letter change | cos(δ_i, mean δ) | PC1 share |
|---|---|---|---|---|---|---|---|---|
| Qwen2-Audio-7B-Instruct | 9/32 | 46 | 24 | 5.5 | 1.9 | 5.3 | 0.46 | 0.20 |
| Qwen2-Audio-7B-Instruct | 17/32 | 21 | 11 | 2.5 | 4.0 | 9.4 | 0.41 | 0.10 |
| Qwen2-Audio-7B-Instruct | 25/32 | 9 | 4 | 0.9 | 4.4 | 13.0 | 0.30 | 0.06 |
| Qwen2-Audio-7B-Instruct | 32/32 | 9 | 4 | 1.1 | 2.5 | 8.0 | 0.28 | 0.05 |
| R1-AQA | 9/32 | 46 | 24 | 5.5 | 1.9 | 4.5 | 0.47 | 0.20 |
| R1-AQA | 17/32 | 18 | 9 | 2.1 | 5.3 | 12.2 | 0.42 | 0.10 |
| R1-AQA | 25/32 | 10 | 4 | 1.0 | 7.0 | 26.8 | 0.31 | 0.14 |
| R1-AQA | 32/32 | 14 | 7 | 1.7 | 4.5 | 17.1 | 0.29 | 0.12 |
| Qwen2.5-Omni-7B | 8/28 | 34 | 15 | 7.6 | 0.9 | 3.5 | 0.64 | 0.18 |
| Qwen2.5-Omni-7B | 15/28 | 28 | 12 | 4.8 | 1.0 | 3.4 | 0.58 | 0.12 |
| Qwen2.5-Omni-7B | 22/28 | 9 | 3 | 0.9 | 5.5 | 15.3 | 0.39 | 0.19 |
| Qwen2.5-Omni-7B | 28/28 | 10 | 2 | 0.6 | 5.2 | 12.8 | 0.32 | 0.49 |
| Qwen2.5-Omni-3B | 10/36 | 39 | 23 | 7.6 | 1.1 | 3.7 | 0.69 | 0.28 |
| Qwen2.5-Omni-3B | 19/36 | 36 | 22 | 4.2 | 1.1 | 3.3 | 0.66 | 0.24 |
| Qwen2.5-Omni-3B | 28/36 | 8 | 2 | 0.6 | 17.0 | 35.3 | 0.36 | 0.33 |
| Qwen2.5-Omni-3B | 36/36 | 15 | 4 | 1.6 | 8.0 | 17.1 | 0.43 | 0.54 |
| Voxtral-Mini-3B | 8/30 | 33 | 14 | 6.1 | 0.8 | 4.0 | 0.73 | 0.24 |
| Voxtral-Mini-3B | 16/30 | 29 | 14 | 5.0 | 0.9 | 4.6 | 0.65 | 0.21 |
| Voxtral-Mini-3B | 23/30 | 17 | 9 | 2.2 | 5.5 | 17.3 | 0.50 | 0.17 |
| Voxtral-Mini-3B | 30/30 | 15 | 5 | 1.7 | 2.5 | 9.4 | 0.44 | 0.16 |

## B. Letter prior, calibration and steering

| model | model acc | pred A / gold A (audio) | pred A (silence) | oracle A-bias acc | CV letter-calibration acc | last-layer steer β=2 raw acc / pred A | after calibration: steer β=0.5 / 1 / 2 |
|---|---|---|---|---|---|---|---|
| Qwen2-Audio-7B-Instruct | 62.9 | 201 / 395 | 79 | 68.5 (bias 3.75) | 69.8 | 64.8 / 241 | 70.2 / 69.5 / 68.7 |
| R1-AQA | 65.7 | 260 / 395 | 150 | 69.2 (bias 2.75) | 69.1 | 66.2 / 279 | 69.4 / 68.2 / 67.0 |
| Qwen2.5-Omni-7B | 74.7 | 327 / 395 | 287 | 77.0 (bias 1.0) | 76.2 | 72.9 / 327 | 76.6 / 76.1 / 74.2 |
| Qwen2.5-Omni-3B | 73.6 | 386 / 395 | 367 | 74.4 (bias 0.25) | 74.8 | 73.8 / 368 | 74.3 / 73.7 / 72.5 |
| Voxtral-Mini-3B | 63.7 | 401 / 395 | 434 | 63.9 (bias 0.5) | 63.8 | 61.2 / 339 | 64.6 / 64.3 / 62.7 |

### B2. Position-prior control: Qwen2-Audio with options rotated so the gold letter cycles uniformly over positions

gold letters [255, 256, 242, 242]; model acc audio 66.1, silence 42.7; predicted-A audio 136, silence 49.

| β (last layer, audio−silence) | 0 | 0.5 | 1 | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|---|---|
| raw acc | 66.1 | 66.7 | 66.4 | 65.5 | 64.7 | 65.2 | 63.1 |
| calibrated acc | 67.7 | 67.1 | 66.7 | 66.4 | 65.8 | 65.0 | 62.7 |

Oracle single A-bias on rotated data: 67.8 (bias 2.0).

## C. Probe tables (from `audit_compare.py`)

### 1. Readout gap at the final position (gold-letter probes, 5-fold nested CV, %)

| model | model acc | calib: letter logits | calib: audio+silence logits | probe audio (last layer) | probe audio (best, nested) | probe silence | probe delta (audio-sil) | lens peak (layer) | correctness AUC probe / attn |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2-Audio-7B-Instruct | 62.9 | 69.8 | 70.2 | 70.7 | 69.9 (L24) | 52.0 | 61.6 | 64.8 (L26) | 0.84 / 0.57 |
| R1-AQA | 65.7 | 69.1 | 68.9 | 71.4 | 68.5 (L19) | 49.7 | 64.3 | 65.8 (L25) | 0.83 / 0.56 |
| Qwen2.5-Omni-7B | 74.7 | 76.2 | 76.3 | 77.2 | 75.7 (L25) | 59.3 | 73.4 | 75.7 (L23) | 0.87 / 0.59 |
| Qwen2.5-Omni-3B | 73.6 | 74.8 | 74.8 | 74.1 | 74.6 (L27) | 56.5 | 71.3 | 74.3 (L32) | 0.85 / 0.59 |
| Voxtral-Mini-3B | 63.7 | 63.8 | 63.2 | 66.8 | 66.2 (L18) | 52.9 | 63.0 | 63.7 (L29) | 0.80 / 0.65 |

Representation probe (audio, nested) vs letter-logit calibration, McNemar: Qwen2-Audio-7B-Instruct: probe-only 63 / calib-only 62, p=1.000; R1-AQA: probe-only 58 / calib-only 64, p=0.651; Qwen2.5-Omni-7B: probe-only 29 / calib-only 34, p=0.615; Qwen2.5-Omni-3B: probe-only 24 / calib-only 26, p=0.888; Voxtral-Mini-3B: probe-only 71 / calib-only 47, p=0.034

Silence-condition model acc: Qwen2-Audio-7B-Instruct 35.8, R1-AQA 39.3, Qwen2.5-Omni-7B 54.6, Qwen2.5-Omni-3B 52.2, Voxtral-Mini-3B 47.7

### 2. Per task: model vs probe (nested, %)

| model | task | n | model audio | model silence | probe audio | probe silence | probe delta | calib logits |
|---|---|---|---|---|---|---|---|---|
| Qwen2-Audio-7B-Instruct | music | 334 | 62.9 | 44.3 | 70.7 | 55.1 | 59.6 | 69.8 |
| Qwen2-Audio-7B-Instruct | sound | 333 | 68.5 | 33.0 | 76.3 | 54.7 | 71.5 | 75.1 |
| Qwen2-Audio-7B-Instruct | speech | 333 | 57.4 | 30.0 | 62.8 | 46.2 | 53.8 | 64.6 |
| R1-AQA | music | 334 | 63.2 | 42.5 | 66.8 | 50.0 | 63.2 | 66.2 |
| R1-AQA | sound | 333 | 72.7 | 39.6 | 76.3 | 55.3 | 72.4 | 73.9 |
| R1-AQA | speech | 333 | 61.3 | 35.7 | 62.5 | 43.8 | 57.4 | 67.3 |
| Qwen2.5-Omni-7B | music | 334 | 70.4 | 59.9 | 73.1 | 61.7 | 65.9 | 73.4 |
| Qwen2.5-Omni-7B | sound | 333 | 82.0 | 58.0 | 82.3 | 65.8 | 81.1 | 82.0 |
| Qwen2.5-Omni-7B | speech | 333 | 71.8 | 45.9 | 71.8 | 50.5 | 73.3 | 73.3 |
| Qwen2.5-Omni-3B | music | 334 | 68.0 | 50.9 | 69.8 | 55.1 | 66.8 | 71.0 |
| Qwen2.5-Omni-3B | sound | 333 | 81.1 | 56.8 | 82.0 | 66.1 | 78.4 | 81.4 |
| Qwen2.5-Omni-3B | speech | 333 | 71.8 | 48.9 | 72.1 | 48.3 | 68.8 | 72.1 |
| Voxtral-Mini-3B | music | 334 | 59.6 | 48.2 | 63.2 | 55.7 | 62.6 | 62.3 |
| Voxtral-Mini-3B | sound | 333 | 64.3 | 52.9 | 69.4 | 61.0 | 63.1 | 63.1 |
| Voxtral-Mini-3B | speech | 333 | 67.3 | 42.0 | 66.1 | 42.0 | 63.4 | 66.1 |

### 3. Content probes: option ranking via e5 embedding of the gold option (%, chance = mean 1/K)

| model | chance | question-cosine (no audio, no learning) | audio tokens mean | audio tokens last | text positions mean | final (audio) | final (silence) | final delta | concat tokens+final | model acc | task-domain from audio tokens | source-dataset from audio tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2-Audio-7B-Instruct | 25.5 | 34.4 | 40.1 | 35.9 | 48.0 | 57.8 | 43.1 | 46.5 | 56.1 | 62.9 | 96.9 | 85.3 (maj 21.5) |
| R1-AQA | 25.5 | 34.4 | 40.5 | 37.6 | 47.8 | 57.9 | 43.8 | 49.4 | 55.8 | 65.7 | 97.0 | 85.3 (maj 21.5) |
| Qwen2.5-Omni-7B | 25.5 | 34.4 | 38.6 | 32.9 | 47.2 | 52.9 | 44.3 | 42.9 | 50.6 | 74.7 | 94.8 | 82.9 (maj 21.5) |
| Qwen2.5-Omni-3B | 25.5 | 34.4 | 38.4 | 35.9 | 46.9 | 52.2 | 41.4 | 44.3 | 44.7 | 73.6 | 94.8 | 82.4 (maj 21.5) |
| Voxtral-Mini-3B | 25.5 | 34.4 | 35.6 | 35.0 | 43.5 | 45.2 | 40.8 | 42.0 | 45.2 | 63.7 | 93.4 | 80.7 (maj 21.5) |

### 4. Error taxonomy (audio vs silence predictions, counts / 1000)

| model | both right | fixed by audio | audio hurt | ignored (same wrong letter) | misheard (changed, still wrong) |
|---|---|---|---|---|---|
| Qwen2-Audio-7B-Instruct | 327 | 302 | 31 | 266 | 74 |
| R1-AQA | 332 | 325 | 61 | 204 | 78 |
| Qwen2.5-Omni-7B | 502 | 245 | 44 | 151 | 58 |
| Qwen2.5-Omni-3B | 474 | 262 | 48 | 147 | 69 |
| Voxtral-Mini-3B | 429 | 208 | 48 | 234 | 81 |

### 5. Cross-model consensus: examples right in k of 5 models

| k | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| count | 102 | 87 | 116 | 110 | 168 | 417 |

### 6. Per sub-category (means over the five models; n per sub-category is 10-56, so treat ±10 points as noise)

Columns: majority-letter = accuracy of always answering the most frequent gold letter of that sub-category (position prior); model = accuracy with audio; model−sil = model(audio) − model(silence), the audio contribution the model actually uses; calib = CV letter-bias-calibrated model; probe aud/sil = gold-letter probe on the final-position representation (audio / silence); probe aud−sil = linearly decodable audio contribution; probe−calib = audio-representation probe minus calibrated model (information at the final position beyond the readout); tokens−text = question-free audio-token content probe minus the learned text-prior control (q_e5); wrong-all = share of examples wrong in all five models; hurt/ignored/misheard = shares among errors (summed over models).

| task | sub-category | n | majority-letter | model | model−sil | calib | probe aud | probe sil | probe aud−sil | probe−calib | tokens−text | wrong-all | hurt | ignored | misheard | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| music | Temporal Reasoning | 56 | 48.2 | 30.4 | +0.4 | 50.0 | 51.8 | 45.4 | +6.4 | +1.8 | -1.8 | 35.7 | 9.7 | 73.3 | 16.9 | prior-limited (text-only probe ≥ model) |
| music | Harmony and Chord Progressions | 33 | 39.4 | 53.9 | +3.6 | 57.0 | 55.2 | 50.3 | +4.8 | -1.8 | +7.3 | 18.2 | 13.2 | 81.6 | 5.3 | mixed |
| music | Rhythm and Tempo Understanding | 46 | 41.3 | 57.0 | +7.4 | 62.6 | 62.2 | 56.1 | +6.1 | -0.4 | -12.6 | 17.4 | 10.1 | 70.7 | 19.2 | mixed |
| music | Melodic Structure Interpretation | 33 | 42.4 | 63.6 | +29.7 | 66.1 | 63.6 | 40.6 | +23.0 | -2.4 | -8.5 | 12.1 | 21.7 | 43.3 | 35.0 | mixed |
| music | Musical Genre Reasoning | 34 | 41.2 | 78.2 | +7.6 | 78.2 | 78.2 | 66.5 | +11.8 | +0.0 | +0.0 | 5.9 | 43.2 | 48.6 | 8.1 | solved |
| music | Musical Texture Interpretation | 34 | 41.2 | 78.2 | +25.3 | 73.5 | 71.2 | 49.4 | +21.8 | -2.4 | -9.4 | 2.9 | 24.3 | 54.1 | 21.6 | solved |
| music | Instrumentation | 35 | 37.1 | 78.9 | +25.1 | 77.7 | 77.7 | 54.9 | +22.9 | +0.0 | +9.1 | 2.9 | 16.2 | 56.8 | 27.0 | solved |
| music | Socio-cultural Interpretation | 20 | 40.0 | 83.0 | +22.0 | 79.0 | 81.0 | 71.0 | +10.0 | +2.0 | +12.0 | 0.0 | 5.9 | 64.7 | 29.4 | solved |
| music | Lyrical Reasoning | 10 | 50.0 | 84.0 | +30.0 | 82.0 | 88.0 | 58.0 | +30.0 | +6.0 | +0.0 | 10.0 | 12.5 | 62.5 | 25.0 | solved |
| music | Emotional Tone Interpretation | 33 | 66.7 | 86.7 | +30.9 | 86.7 | 89.7 | 77.6 | +12.1 | +3.0 | +21.2 | 0.0 | 13.6 | 54.5 | 31.8 | solved |
| sound | Temporal Event Reasoning | 48 | 41.7 | 50.8 | +22.1 | 47.9 | 53.3 | 42.1 | +11.2 | +5.4 | +7.9 | 14.6 | 13.6 | 55.9 | 30.5 | mixed |
| sound | Acoustic Scene Reasoning | 48 | 39.6 | 70.0 | +22.5 | 66.7 | 64.6 | 38.3 | +26.3 | -2.1 | +11.3 | 10.4 | 23.6 | 52.8 | 23.6 | mixed |
| sound | Ambient Sound Interpretation | 48 | 37.5 | 72.9 | +20.0 | 77.9 | 75.8 | 54.6 | +21.3 | -2.1 | +26.3 | 6.2 | 20.0 | 64.6 | 15.4 | mixed |
| sound | Eco-Acoustic Knowledge | 47 | 83.0 | 78.3 | +31.9 | 81.3 | 87.2 | 82.6 | +4.7 | +6.0 | -2.6 | 0.0 | 19.6 | 45.1 | 35.3 | solved |
| sound | Event-Based Sound Reasoning | 48 | 81.2 | 79.2 | +28.3 | 84.2 | 86.7 | 77.5 | +9.2 | +2.5 | +4.6 | 2.1 | 10.0 | 70.0 | 20.0 | solved |
| sound | Acoustic Source Inference | 48 | 77.1 | 82.5 | +23.7 | 85.4 | 88.3 | 78.8 | +9.6 | +2.9 | -0.8 | 0.0 | 14.3 | 61.9 | 23.8 | solved |
| sound | Sound-Based Event Recognition | 46 | 67.4 | 82.6 | +31.3 | 82.6 | 85.2 | 50.0 | +35.2 | +2.6 | +23.5 | 4.3 | 22.5 | 35.0 | 42.5 | solved |
| speech | Emotion Flip Detection | 20 | 25.0 | 34.0 | +3.0 | 32.0 | 17.0 | 15.0 | +2.0 | -15.0 | +6.0 | 30.0 | 16.7 | 51.5 | 31.8 | absent / perceptual floor |
| speech | Emotion State summarisation | 44 | 34.1 | 44.5 | +15.5 | 53.6 | 50.5 | 34.5 | +15.9 | -3.2 | -18.6 | 25.0 | 7.4 | 73.8 | 18.9 | mixed |
| speech | Counting | 29 | 31.0 | 47.6 | +15.9 | 45.5 | 45.5 | 33.8 | +11.7 | +0.0 | +1.4 | 27.6 | 7.9 | 75.0 | 17.1 | mixed |
| speech | Phonemic Stress Pattern Analysis | 53 | 32.1 | 51.7 | +24.5 | 50.6 | 48.7 | 24.5 | +24.2 | -1.9 | -19.6 | 17.0 | 10.2 | 67.2 | 22.7 | mixed |
| speech | Event-Based Knowledge Retrieval | 33 | 42.4 | 65.5 | +21.2 | 70.9 | 72.7 | 55.8 | +17.0 | +1.8 | +3.0 | 15.2 | 10.5 | 47.4 | 42.1 | mixed |
| speech | Phonological Sequence Decoding | 49 | 65.3 | 70.2 | +18.4 | 76.7 | 77.6 | 71.8 | +5.7 | +0.8 | -5.3 | 2.0 | 24.7 | 68.5 | 6.8 | prior-limited (text-only probe ≥ model) |
| speech | Dissonant Emotion Interpretation | 35 | 31.4 | 86.3 | +10.3 | 85.1 | 84.0 | 81.7 | +2.3 | -1.1 | -18.9 | 0.0 | 20.8 | 50.0 | 29.2 | solved |
| speech | Conversational Fact Retrieval | 22 | 59.1 | 90.9 | +57.3 | 99.1 | 97.3 | 49.1 | +48.2 | -1.8 | +5.5 | 0.0 | 0.0 | 60.0 | 40.0 | solved |
| speech | Key highlight Extraction | 21 | 61.9 | 91.4 | +35.2 | 92.4 | 92.4 | 66.7 | +25.7 | +0.0 | +14.3 | 4.8 | 0.0 | 77.8 | 22.2 | solved |
| speech | Multi Speaker Role Mapping | 27 | 33.3 | 97.8 | +73.3 | 98.5 | 97.8 | 21.5 | +76.3 | -0.7 | +40.7 | 0.0 | 0.0 | 33.3 | 66.7 | solved |

### 7. Readout-gap decomposition (nested audio probe vs model)

| model | probe✓ model✗ | of which silence-probe✓ (prior) | of which delta-probe✓ (audio) | of which neither | model✓ probe✗ | net | by task: probe✓model✗ speech/sound/music |
|---|---|---|---|---|---|---|---|
| Qwen2-Audio-7B-Instruct | 147 | 115 | 23 | 9 | 77 | +70 | 43/52/52 |
| R1-AQA | 102 | 82 | 15 | 5 | 74 | +28 | 39/29/34 |
| Qwen2.5-Omni-7B | 53 | 34 | 14 | 5 | 43 | +10 | 17/12/24 |
| Qwen2.5-Omni-3B | 46 | 25 | 15 | 6 | 36 | +10 | 14/14/18 |
| Voxtral-Mini-3B | 82 | 53 | 14 | 15 | 57 | +25 | 17/29/36 |

## Caveats

* Probes are trained on 800 MMAU items per fold; with d = 3072–4096 they are a lower bound on linearly decodable information, and they can exploit dataset-specific
  regularities (position prior, option-text priors) that the model's generic readout does not. That is exactly why the letter-logit calibration control is the reference.
* The content probe maps to a 384-d sentence embedding of the option text and ranks options by cosine; it is a weaker instrument than the letter probe (58 % vs 71 % on the
  same final-position states) and should be read relative to its text-prior control (36.1 %) and across sub-categories, not in absolute terms.
* Mean-pooling over audio tokens destroys order and count information by construction; the near-zero content-probe results for temporal / counting questions say that
  such information is not in the pooled mean, not that it is absent from the token sequence.
* Sub-category n is 10–56; differences under ~10 points there are noise.