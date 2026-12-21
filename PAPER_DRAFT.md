# Where Does "Audio Steering" Gain Come From? A Controlled Audit of Audio–Silence Interventions in Large Audio-Language Models

*Draft v0.2 (2026-12-22). 中文说明：这是把整条证据链（复现 → 字母先验 → 信息审计 → 三个设计 → TFO-01 → TFO-02）写成论文初稿的骨架；所有数字来自 `~/steering/results`、`TFO-01/results`、`TFO-02/results`，TFO-02 的数字与 `TFO-02/REPORT.html` 一致。参考文献条目标 [verify] 的需要核对出处；正文措辞待润色。*

## Abstract

Activation steering with an "audio minus silence" contrast has been reported to raise the MMAU accuracy of large audio-language models (LALMs) by up to 8 points, with the interpretation that the models hold acoustic evidence they fail to read out. We replicate the localisation step on five LALMs but not the gain, and trace the reported improvement to two confounds: a skewed gold-letter distribution interacting with a letter-position bias, and generic contrastive decoding under weak prompts. A linear information audit finds no audio information at the final position that an 8-parameter letter calibration cannot also recover. Three post-audit interventions (attention amplification, in-span steering, contrastive decoding) and a pre-registered intermediate-layer correction rule are null or negative under option rotation. Partitioning errors by their silence-condition answer shows that 55–70 % of the remaining errors are "ignored-audio" errors in which real audio does not move the final answer at all, while 42–52 % of MMAU test-mini is answerable from text alone. Upstream diagnostics on three models show that in these errors the encoder separates the real clip from a same-domain mismatched clip as well as it does for items that audio fixes, and the last token attends to the audio span just as much, yet the answer position barely moves when the clip is swapped (centred cosine distance 0.18–0.19 vs 0.37–0.40). Asking the model to describe the audio and answer from the description, or handing the description to another model, recovers essentially nothing on these items (24–35 % vs 25 % chance) while losing 4–10 points overall: the missing information is not extracted in any usable form. A label-free letter-prior correction estimated from 20 unlabeled items gives +2.2 points on Qwen2-Audio in a single forward pass, and permutation averaging +6.1 with four passes. We release per-item predictions and recommend that any inference-time audio intervention on multiple-choice benchmarks report rotated and debiased baselines and results on the audio-necessary subset.

## 1. Introduction

- Claim under test: arXiv 2603.06854 ("Are Audio-Language Models Listening?") locates audio-specialist attention heads by audio-attention mass and steers the residual stream at the final position with the difference between real-audio and silence runs, reporting Qwen2-Audio 49.2→57.3 and R1-AQA 64.5→69.4 on MMAU test-mini.
- Why it matters: if LALMs carry unread acoustic evidence, training-free inference-time correction is possible; if they do not, the remaining errors are perception or integration failures that only training can fix, and reported gains are evaluation artefacts.
- Contributions: (i) five-model replication with matched random-head and rotation controls; (ii) an information audit separating readout gaps from letter-prior effects; (iii) three steering designs and one pre-registered intermediate-layer method, all null; (iv) an error partition and upstream diagnostics (representation flow, attention, caption-then-answer) that locate the remaining failures at feature extraction rather than attention allocation, read-out or reasoning; (v) a label-free single-pass debiasing baseline and an audio-necessary subset for fair evaluation.

## 2. Setup

- Data: MMAU test-mini, 1000 items (sound 333, music 334, speech 333), K=4 options for 948 items (2/5/8 for 27/24/1). Local copy verified identical (ids, questions, choices, answers) to the official GitHub metadata labelled MMAU-v05.15.25. 904 unique audio clips (82 used twice, 7 three times); all bootstrap CIs cluster by audio md5.
- Models: Qwen2-Audio-7B-Instruct, R1-AQA (Qwen2-Audio GRPO fine-tune), Qwen2.5-Omni-7B and -3B (thinker), Voxtral-Mini-3B-2507. bf16, eager attention where attentions are read.
- Prompt P0: question, "Please choose the answer from the following options:", lettered options, "Answer with the option's letter from the given choices directly." Scoring by the argmax over option-letter logits at the first answer token (native top-1 token is a letter in 100 % of items for the three primary models).
- Conditions: real audio; equal-length silence; same-domain, duration-matched mismatched audio (seed 0; 97.5 % within 10 % duration; never the same clip).
- Controls used throughout: option rotation (all K cyclic rotations, item-level mean), 8-parameter per-letter calibration (nested CV; label-based, reported as a ceiling only), matched random heads, McNemar exact tests, 10 000-sample cluster bootstrap.

## 3. Finding 1 — Localisation replicates, the gain does not

| model | baseline | silence only | paper method K=20 | random heads | listening AUC (random) |
|---|---|---|---|---|---|
| Qwen2-Audio-7B-Instruct | 62.9 | 35.8 | 64.8 (+1.9, p=.03) | 64.5±0.5 | 0.73 (0.55) |
| R1-AQA | 65.7 | 39.3 | 65.4 (−0.3) | 65.3±0.2 | 0.76 (0.59) |
| Qwen2.5-Omni-7B | 74.7 | 54.6 | 73.9 (−0.8) | 74.1±0.3 | 0.67 (0.58) |
| Qwen2.5-Omni-3B | 73.6 | 52.2 | 75.1 (+1.5, p=.10) | 74.1±0.5 | 0.78 (0.59) |
| Voxtral-Mini-3B | 63.7 | 47.7 | 63.6 (−0.1) | 63.4±0.3 | 0.69 (0.62) |

Specialist heads have higher correctness AUC than random heads and the layer sets agree with the paper; no (layer, β) oracle exceeds +1.5; residual norms grow ~100× across depth so mid-layer deltas added at the last layer are numerically negligible.

## 4. Finding 2 — The gain is a letter-prior correction

- Gold letters in test-mini: A/B/C/D = 395/271/208/126. Qwen2-Audio predicts A 201 times with audio and 79 with silence; the audio−silence delta therefore carries a "back toward A" component. Steering at β=2 moves predicted-A from 201 to 241 (+1.9); a single oracle A-bias gives +5.6; CV calibration +6.9; after calibration steering adds nothing on any model (best +0.4/+0.3/+0.4/−0.5/+0.8).
- Under option rotation (gold uniform over positions) the paper method gives +0.5/+0.0/+0.2/−0.3/+0.4 (all n.s.); rotation alone moves the baselines by ±4 points (Qwen2-Audio 62.9→66.1, Voxtral 63.7→59.6).
- Prompt regime: with the MMAU-native prompt and no answer-format instruction (first token is a letter in only 2 % of items, baseline 60.3) the method gives +4.9 but matched random heads give +3.7 and a scalar logit contrast +3.3: generic contrastive decoding, not head-specific. Adding the instruction alone raises the baseline to 62.9.

## 5. Finding 3 — No unread audio information at the final position

- Gold-letter probes on the final-position residual beat the model by +7.0/+2.8/+1.0/+1.0/+2.5, but an 8-parameter calibration on the model's own letter logits recovers the same amount on four of five models (McNemar p = 1.0/0.65/0.62/0.89; Voxtral +2.4, p=.034). Of Qwen2-Audio's 147 probe fixes, 115 are also fixed by a text-only (silence) probe and 23 need the audio delta.
- Delta composition: in the first half of the network, source-dataset identity explains 33–50 % of delta variance and task domain 14–25 %; the gold letter 1–2 %. In the last quarter the decision shift explains 8–35 %.
- Audio-token stream (question-free): domain 93–97 % and source dataset 81–85 % decodable; a pooled content probe reaches 36–41 % against a 36.1 % text-prior control, strong for speaker-role/sound-event/tone sub-categories (+21 to +41) and absent for emotion-per-speaker, counting, tempo and music-temporal questions.

## 6. Finding 4 — Three post-audit designs are null (Qwen2-Audio, rotated, baseline 66.1)

| design | best variant | Δ | p | after calibration |
|---|---|---|---|---|
| A attention amplification toward the audio span | specialist K=20 | −0.3 | .61 | +0.1 |
| B in-span token-level steering, layers 8–24 | silence-token ref, L20 β=0.8 | +0.6 | .26 | 0.0 |
| C1 audio-POPE yes/no contrastive decoding (612 q.) | α=0.5 | +1.5 vs threshold-calibrated | .24 | — |
| C2 free-form VCD-style contrastive decoding | α=0.5 | −0.7 | .28 | — |

## 7. Finding 5 — Intermediate-layer "support" follows the letter, not the content (TFO-01, pre-registered)

- Readout: output of every decoder block at the last prompt token through the native final norm and LM head; window = layers 50–90 %. Rule: replace the last-layer top-1 a by top-2 b iff b is rank-1 in a strict majority of window layers and in ≥3 consecutive layers. Single forward, no training, no labels.
- Formal (all rotations, 3974 rows/model): Qwen2-Audio 65.16→64.12 (Δ −1.04, CI [−1.68, −0.42]); Omni-3B 73.79→71.73 (−2.06, [−2.80, −1.34]); Voxtral 60.05→54.36 (−5.68, [−6.80, −4.57]). Equal-count min-margin flips −0.46/−0.34/−0.56; random flips −3.4/−3.8/−8.7.
- Gold stable support on wrong rows 5.1/6.2/16.9 % vs. false support for b on correct rows 3.5/4.4/17.2 %; real audio gives less b-support than silence or mismatched audio even when b is correct; across rotations stable support follows the letter position (36/31/59 %) more than the content (22/8/8 %). The pre-registered stop rule fired.

## 8. Finding 6 — Error partition: text shortcuts and ignored audio

Rows over all rotations, three primary models (Qwen2-Audio / Omni-3B / Voxtral):

| cell | definition | share of rows |
|---|---|---|
| text-solvable, kept | silence right, audio right | 38.4 / 47.3 / 39.9 % |
| audio fixed | silence wrong, audio right | 26.2 / 26.1 / 20.1 % |
| audio broke | silence right, audio wrong | 4.0 / 4.9 / 5.6 % |
| ignored | both wrong, same answer | 24.4 / 14.7 / 25.3 % |
| misheard | both wrong, different answer | 6.9 / 7.0 / 9.1 % |

Silence-only accuracy is 42.4/52.2/45.5 % (chance 25 %). "Ignored" errors are 55–70 % of all errors: real audio does not move the final letter at all, which is why no final-position readout can recover them.

## 9. Finding 7 — Upstream diagnostics: the audio is looked at but not extracted

- Method. For every item in its original option order we run real audio, equal-length silence and the same-domain mismatched clip, and measure the centred cosine distance between the real and mismatched runs at four places: encoder output, mean over the audio span, mean over the text span, and the last prompt token, per layer. Audio tokens precede the question in all three templates, so the audio-span state is question-independent and the mismatch-condition audio span is simply the donor's own. We also record the last token's attention mass on the audio span.
- Result (Qwen2-Audio / Omni-3B / Voxtral; ignored vs audio-fixed, n = 266/302, 147/262, 234/208). The audio span itself moves as much for ignored items as for audio-fixed items (window-layer distance 0.61 vs 0.62, 0.60 vs 0.67, 0.60 vs 0.63; all difference CIs cover 0) and the encoder-output distances do not differ: the encoder separates the two clips equally well in both groups. The last token, however, moves far less for ignored items (0.18 vs 0.37, −0.19 [−0.21, −0.16]; 0.19 vs 0.40, −0.21 [−0.24, −0.18]; 0.19 vs 0.40, −0.21 [−0.25, −0.17]). The difference is not a by-product of the decision flipping: restricted to items whose answer does not change under the mismatched clip it remains −0.10 [−0.13, −0.07], −0.07 [−0.11, −0.03] and −0.06 [−0.10, −0.02]. Attention mass from the last token onto the audio span is the same in both groups (0.356 vs 0.360, 0.034 vs 0.036, 0.013 vs 0.016; Qwen2-Audio's last token puts over a third of its attention on the audio in every group). The text span shows the same ordering at a smaller scale (0.13 vs 0.18, 0.06 vs 0.09, 0.07 vs 0.11). For Omni-3B the gap is already present in layers 1–9 (0.29 vs 0.38), where the last token's only link to the audio is its attention read-out; for Qwen2-Audio and Voxtral it opens in the middle layers.
- Reading. In ignored-audio errors the model does look at the audio as much as elsewhere, and the audio representation is as clip-specific as elsewhere, but what the question and answer positions read out of it is not clip-specific: an integration (read-out) failure rather than an encoder failure or an attention-allocation failure. The pattern holds within each of the three task domains. The within-window last-token distance predicts whether the mismatched clip changes the answer with AUC 0.82 / 0.76 / 0.81, whereas attention mass predicts it at 0.55 / 0.59 / 0.57, consistent with the earlier finding that correctness is better read from the residual than from attention.
- Caption-then-answer. Each model writes a question-agnostic description of every clip (904) and a question-aware description of every item (1000; "describe only, do not answer"); the same model, and each other model, then answers from the description plus the P0 prompt in a text-only forward pass, over all K rotations. Controls: pure text (no audio, no description) and end-to-end.
- Result (Qwen2-Audio / Omni-3B / Voxtral, item-level means). Pure text 41.4 / 50.9 / 42.1; own description → answer 55.4 / 64.7 / 55.9 (question-agnostic) and 55.5 / 64.9 / 53.6 (question-aware); end-to-end 65.2 / 73.8 / 60.0. The description carries most of the audio contribution (+14 / +14 / +14 over pure text) but loses 9–10 points for the Qwen models and 4–6 for Voxtral (all CIs exclude 0). In the audio-fixed cell the loss is large (66–73 % vs 91 / 92 / 82 %): end-to-end uses information the model does not verbalise. In the ignored cell the description recovers almost nothing: 32–35 / 24–26 / 24–26 % against pure text 28 / 16 / 21 % and chance 25 %; the best other model's description reaches at most 35 / 32 / 35 %.
- Cross-model matrix (question-aware; rows = answering model, columns = describing model): Qwen2-Audio 55.5 / 57.1 / 51.5; Omni-3B 62.7 / 64.9 / 58.9; Voxtral 57.9 / 60.0 / 53.6. Voxtral answering from another model's description (60.0–60.6) matches its own end-to-end accuracy (60.0), whereas its own descriptions give 53.6–55.9 and are the least useful to the other two models: Voxtral's deficit is on the perception/description side. Descriptions from Omni-3B are the most useful for every answerer.
- Reading. Ignored-audio errors are not recoverable by verbalising the audio, by the model itself or by a different model: the task-relevant feature is not extracted in a usable form (a perception / feature-extraction floor), consistent with the representational finding that the answer position does not become clip-specific although the model attends to the audio.

## 10. Finding 8 — Position bias and a label-free single-pass correction

- Under rotation (gold uniform), Qwen2-Audio's predicted-letter marginal is A/B/C/D = 12/20/38/30 % with audio and 5/14/45/36 % with silence; accuracy by gold position is 43/61/82/74 %. Omni-3B is unbiased (27/24/24/25). Voxtral is mildly biased (28/23/28/20).
- Rotation consistency (same content in all K rotations): 45.6/75.2/48.6 % with audio, 14.9/58.2/30.0 % with silence.
- PriDe-style label-free debiasing (prior = mean letter softmax over a small unlabeled calibration set, single forward): Qwen2-Audio +2.18 pp [+1.44, +2.92] with a silence-estimated prior (+2.14 from 20 items, 100 % of 50 subsets positive); Omni-3B −0.07; Voxtral +0.42 [−0.35, +1.20]. A silence prior beats an audio prior (+2.2 vs +1.2) because the audio prior absorbs correct answers.
- Permutation averaging (K forwards): +6.14/+1.21/+2.95 pp. For Voxtral the gap between averaging and debiasing shows that its inconsistency is item-level instability rather than a global letter prior.

## 11. Finding 9 — The audio-necessary subset

- Items wrong under silence in the original order: 642/478/523 per model; wrong in all three models: 267 (sound 82, music 86, speech 99); wrong under silence in all rotations for all three: 59.
- Native accuracy on the 267-item intersection: 49.6/53.3/37.7 %; on the 59-item stable intersection: 36.9/43.6/27.1 %. No method (vote, debias, TFO-01 rule) changes these by more than noise.
- Label candidates: only 6 items where all three models choose the same non-gold content in every rotation (4 of them also chosen by R1-AQA and Omni-7B); the official v05.15.25 answers agree with the local gold on all 1000 items.

## 12. Discussion and recommendations

1. On MMAU, linearly available audio information is already in the decision; inference-time amplification at the final position, in attention, or inside the audio span does not create new correct answers.
2. Reported steering or contrastive-decoding gains must be compared against (a) rotated or label-free-debiased baselines, (b) matched random heads, (c) the same prompt regime, and (d) the audio-necessary subset.
3. Evaluation practice: state the answer-format instruction, rotate options or report the letter marginal; rotation alone moves leaderboards by ±4 points.
4. The remaining errors are not caption-recoverable and not attention-starved; the answer position simply does not become clip-specific. This points at the encoder–adapter interface (what features reach the language model) rather than at how the language model allocates attention or reads its residual stream. Inference-time interventions on the language-model side have no purchase here; improving these items means changing what the audio tower and projector expose, i.e. training.

## 13. Limitations

Single benchmark; letter-logit scoring rather than free generation (first token is a letter 100 % of the time under P0, 2 % under the native prompt); probes are lower bounds on linear information and can exploit dataset regularities (hence the calibration control); pooled audio-token probes destroy order; sub-category n is 10–56.

## 14. Reproducibility

Scripts and per-item predictions: `~/steering` (replication, audit, designs), `~/steering/TFO-01` (pre-registered rule; `run_all.sh`), `~/steering/TFO-02` (this round; `chain_A.sh`, `chain_B.sh`, `debias.py`, `subset_labels.py`, `analyse_flow.py`, `analyse_caption.py`, `report.py`). Config files record all pre-registered parameters; code versions are git-tagged before results are read.

## References [verify]

- Are Audio-Language Models Listening? (arXiv 2603.06854).
- MMAU: A Massive Multi-Task Audio Understanding and Reasoning Benchmark (Sakshi et al., 2024; v05.15.25 revision).
- Large Language Models Are Not Robust Multiple Choice Selectors / PriDe (Zheng et al., 2023).
- Mitigating Object Hallucinations in LVLMs through Visual Contrastive Decoding (Leng et al., 2023).
- Inference-Time Intervention (Li et al., 2023); logit lens (nostalgebraist, 2020); POPE (Li et al., 2023).
