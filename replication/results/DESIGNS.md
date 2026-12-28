# Three steering designs after the audit — Qwen2-Audio-7B-Instruct, MMAU test-mini

Protocol for A and B: option order rotated so the gold letter is uniform (removes the position prior); letter-logit scoring; strength
(attention bias b or in-span β) chosen by 5-fold CV; specialist heads selected on the training folds; McNemar vs the unsteered baseline;
'calibrated' = 8-parameter letter-logit calibration (nested CV) applied to both; 'gated' = intervene only when an out-of-fold correctness
probe on the unsteered final-position residual is below a CV-chosen threshold.

## Design A: attention amplification toward the audio span

Baseline (rotated) 66.1; calibrated baseline 67.7; correctness-probe AUC 0.80.

| family | strength curve (acc %) | CV acc | Δ vs baseline | McNemar (+/−, p) | calibrated (best strength) Δ | gated CV acc (p) | flips: fixed-ignored / fixed-other / broken |
|---|---|---|---|---|---|---|---|
| A/spec20 | 0.5:66.2 1.0:66.0 1.5:65.9 2.0:66.2 3.0:66.3 | 65.8 | -0.3 | +6/−9, p=0.607 | +0.1 | 66.9 (p=0.021) | 2 / 4 / 9 |
| A/rand20_s0 | 0.5:65.8 1.0:66.1 1.5:66.1 2.0:66.5 3.0:66.7 | 66.4 | +0.3 | +8/−5, p=0.581 | -0.7 | 66.8 (p=0.065) | 4 / 4 / 5 |
| A/rand20_s1 | 0.5:66.0 1.0:66.3 1.5:66.0 2.0:66.2 3.0:66.0 | 66.1 | +0.0 | +4/−4, p=1.000 | +0.1 | 66.3 (p=0.688) | 1 / 3 / 4 |
| A/rand20_s2 | 0.5:66.2 1.0:65.8 1.5:65.7 2.0:65.7 3.0:66.0 | 66.2 | +0.1 | +4/−3, p=1.000 | -0.1 | 66.0 (p=1.000) | 3 / 1 / 3 |
| A/speclayers_allheads | 0.5:65.9 1.0:65.9 1.5:65.5 2.0:65.2 3.0:63.9 | 65.6 | -0.5 | +6/−11, p=0.332 | -0.4 | 65.2 (p=0.078) | 4 / 2 / 11 |
| A/allheads | 0.5:66.3 1.0:64.5 1.5:62.7 2.0:60.2 3.0:46.4 | 66.3 | +0.2 | +13/−11, p=0.839 | -0.1 | 66.4 (p=0.581) | 10 / 3 / 11 |

## Design B: in-span token-level steering at a middle layer (continued forward pass)

Baseline (rotated) 66.1; calibrated baseline 67.7; correctness-probe AUC 0.80.

| family | strength curve (acc %) | CV acc | Δ vs baseline | McNemar (+/−, p) | calibrated (best strength) Δ | gated CV acc (p) | flips: fixed-ignored / fixed-other / broken |
|---|---|---|---|---|---|---|---|
| B/dommean/L12 | 0.1:66.1 0.2:65.9 0.4:65.8 0.8:64.8 | 65.8 | -0.3 | +2/−5, p=0.453 | +0.3 | 66.0 (p=1.000) | 1 / 1 / 5 |
| B/dommean/L16 | 0.1:66.2 0.2:66.0 0.4:66.2 0.8:66.3 | 66.0 | -0.1 | +3/−4, p=1.000 | +0.1 | 65.9 (p=0.688) | 2 / 1 / 4 |
| B/dommean/L20 | 0.1:66.2 0.2:66.2 0.4:66.0 0.8:66.0 | 66.2 | +0.1 | +2/−1, p=1.000 | -0.3 | 66.2 (p=1.000) | 1 / 1 / 1 |
| B/dommean/L24 | 0.1:66.1 0.2:66.1 0.4:66.2 0.8:65.9 | 66.0 | -0.1 | +1/−2, p=1.000 | -0.1 | 66.1 (p=1.000) | 0 / 1 / 2 |
| B/dommean/L8 | 0.1:65.8 0.2:65.8 0.4:65.2 0.8:63.4 | 65.7 | -0.4 | +4/−8, p=0.388 | +0.4 | 66.0 (p=1.000) | 2 / 2 / 8 |
| B/dommean_proj/L12 | 0.1:65.6 0.2:65.8 0.4:65.4 0.8:64.4 | 65.8 | -0.3 | +8/−11, p=0.648 | -0.1 | 65.7 (p=0.289) | 4 / 4 / 11 |
| B/dommean_proj/L20 | 0.1:66.0 0.2:65.7 0.4:65.9 0.8:65.8 | 65.8 | -0.3 | +1/−4, p=0.375 | -0.1 | 65.5 (p=0.031) | 0 / 1 / 4 |
| B/siltok/L12 | 0.1:66.1 0.2:66.1 0.4:65.9 0.8:64.4 | 66.0 | -0.1 | +5/−6, p=1.000 | -0.5 | 65.7 (p=0.388) | 2 / 3 / 6 |
| B/siltok/L20 | 0.1:66.2 0.2:66.3 0.4:66.3 0.8:66.7 | 66.7 | +0.6 | +13/−7, p=0.263 | +0.0 | 66.5 (p=0.454) | 4 / 9 / 7 |

## Design C1: audio-POPE (yes/no presence questions from MMAU sound/music options)

| decision rule | acc | F1 | yes-rate on distractors (hallucination) | yes-rate on gold (recall) |
|---|---|---|---|---|
| audio margin > 0 | 66.3 | 73.9 | 62.7 | 95.4 |
| silence margin > 0 (text prior only) | 51.8 | 64.9 | 85.6 | 89.2 |
| audio margin > τ (CV) | 74.2 | 75.5 | 31.4 | 79.7 |
| CD: audio − α·silence > τ (CV) | 75.7 | 77.1 | 30.7 | 82.0 |

McNemar CD vs calibrated baseline: [28, 19, 0.24296021728332556]; CD vs raw baseline: [98, 41, 1.470616773975367e-06]; calibrated vs raw: [96, 48, 7.799113896848747e-05]. CD (α, τ) chosen per fold: [[0.5, 3.0], [0.5, 3.0], [0.5, 3.0], [0.5, 3.0], [0.0, 3.75]].

| sub-category | n | baseline | calibrated | CD |
|---|---|---|---|---|
| Acoustic Source Inference | 96 | 64.6 | 75.0 | 74.0 |
| Ambient Sound Interpretation | 96 | 66.7 | 68.8 | 75.0 |
| Eco-Acoustic Knowledge | 94 | 66.0 | 73.4 | 76.6 |
| Event-Based Sound Reasoning | 96 | 69.8 | 71.9 | 76.0 |
| Instrumentation | 70 | 61.4 | 74.3 | 72.9 |
| Musical Genre Reasoning | 68 | 60.3 | 76.5 | 70.6 |
| Sound-Based Event Recognition | 92 | 72.8 | 80.4 | 82.6 |

## Design C2: free-form answering without options, VCD-style contrastive decoding

| α | gold text in output | distractor text in output | mean length (words) | non-ASCII outputs | McNemar vs α=0 |
|---|---|---|---|---|---|
| 0.0 | 12.3 | 6.3 | 6.3 | 0.3 | [0, 0, 1.0] |
| 0.5 | 11.6 | 6.0 | 6.0 | 1.5 | [12, 19, 0.28104151505976915] |
| 1.0 | 11.1 | 6.3 | 6.0 | 1.8 | [15, 27, 0.08842954698775429] |

By task (gold hit): {"speech": {"0.0": 0.11711711711711711, "0.5": 0.12012012012012012, "1.0": 0.12612612612612611}, "sound": {"0.0": 0.10810810810810811, "0.5": 0.10510510510510511, "1.0": 0.0990990990990991}, "music": {"0.0": 0.1437125748502994, "0.5": 0.12275449101796407, "1.0": 0.10778443113772455}}

Examples:

* gold = “Man” → α=0.0: “A video game.” | α=0.5: “video game” | α=1.0: “video game sound”
* gold = “A woman” → α=0.0: “The speech is from a woman.” | α=0.5: “The speech is from a woman.” | α=1.0: “The speech is from a woman.”
* gold = “Radio” → α=0.0: “The source of the music is a movie soundtrack.” | α=0.5: “电影原声带。” | α=1.0: “电影原声带。”
* gold = “Sound effects” → α=0.0: “The source of the whip cracking is a sound effect in the background.” | α=0.5: “The whip cracking is heard at four distinct intervals: (3.13,3.62” | α=1.0: “The whip cracking originates from 6.23 to 7.02 seconds.”
* gold = “Train” → α=0.0: “The clickety-clack sounds come from railroad tracks.” | α=0.5: “Rail transport.” | α=1.0: “Rail transport.”
* gold = “Car” → α=0.0: “car horn” | α=0.5: “car horn” | α=1.0: “car horn”
* gold = “Woman” → α=0.0: “kitchen” | α=0.5: “kitchen” | α=1.0: “kitchen”
* gold = “Skateboard” → α=0.0: “skateboard” | α=0.5: “Skateboard.” | α=1.0: “Skateboard.”
