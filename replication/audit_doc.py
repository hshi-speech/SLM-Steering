"""Assemble results/AUDIT.md: summary + delta composition + calibration/steering + (optional) rotation control + audit_compare tables."""
import json, os, subprocess, numpy as np
TAGS = [("Qwen2-Audio-7B-Instruct","q2a_instruct"),("R1-AQA","r1aqa"),("Qwen2.5-Omni-7B","qwen25omni"),("Qwen2.5-Omni-3B","omni3b"),("Voxtral-Mini-3B","voxtral")]
cmp_txt = subprocess.run([".venv/bin/python", "audit_compare.py"], capture_output=True, text=True).stdout
D = {n: json.load(open(f"results/audit_delta_{t}.json")) for n, t in TAGS}; RO = {n: json.load(open(f"results/audit_readout_{t}.json")) for n, t in TAGS}
out = ["# Information audit: what is in the audio−silence delta, and is anything left unread?",
"",
"MMAU test-mini (1000), five LALMs. All probes are ridge (dual form) with λ and, where stated, the layer chosen by nested 5-fold CV",
"(folds stratified by task); every number is held-out. Scripts: `cache_tokens.py` (audio-token pooled states), `audit_readout.py`,",
"`audit_content.py` (+`audit_content_ctrl.py`), `audit_delta.py`, `audit_gap_decomp.py`, `audit_compare.py`, `audit_doc.py`.",
"",
"## Summary",
"",
"1. **No unread audio information at the final position.** A gold-letter probe on the final-position residual (best layer, nested CV) beats the model's own",
"   accuracy by +7.0 (Qwen2-Audio), +2.8 (R1-AQA), +1.0/+1.0 (Omni-7B/3B), +2.5 (Voxtral). But an 8-parameter probe on the model's own letter logits",
"   (a per-letter bias / calibration) recovers the same amount on four of five models (McNemar probe vs calibrated: p = 1.0, 0.65, 0.62, 0.89; Voxtral +2.4, p = 0.034).",
"   Decomposing the probe's fixes: on Qwen2-Audio 115 of 147 are also fixed by a text-only (silence) probe, only 23 need the audio delta.",
"2. **The letter-position prior is the hidden variable.** MMAU gold letters are A/B/C/D = 395/271/208/126. Qwen2-Audio predicts A only 201 times with audio and 79 times",
"   with silence; silence drives the model toward C/D. The audio−silence delta therefore contains a 'back toward A' component. Last-layer steering at β=2 moves the",
"   prediction histogram from A=201 to A=241 and gains +1.9; a single oracle A-bias of +3.75 logits gains +5.6; CV calibration gains +6.9. After calibration,",
"   steering adds nothing on any model (best β=0.5: +0.4/+0.3/+0.4/−0.5/+0.8; β≥2 hurts everywhere).",
"3. **What the delta is made of.** In the first half of the network, source-dataset identity explains 33–50 % of the delta's variance and task domain 14–25 %; log-duration",
"   5–10 %; the gold letter 1–2 %. In the last quarter, dataset identity falls to 9–17 %, the gold letter rises to 2.5–8 %, and the change of predicted letter explains",
"   8–35 %. The mean delta direction ('a signal is present') has cosine 0.5–0.7 with individual deltas early and 0.3–0.4 late. So the audio−silence contrast is",
"   dominated by nuisance (recording source / domain / generic presence) in the layers the paper aggregates and by the decision shift in the layers that matter.",
"4. **What the audio-token stream carries (question-free).** Task domain is decodable at 93–97 % and source dataset at 81–85 % (majority 21.5 %) from the mean audio-token",
"   state at every layer. A question-free probe that maps the pooled audio-token state to the gold option's text embedding reaches 36–41 % (chance 25.5 %), barely above",
"   a learned text-prior control (36.1 %); the final position reaches 45–58 %, the text positions 44–48 %. Pooled audio-token content is strong for speaker-role,",
"   sound-event and tone sub-categories (+21 to +41 over the text prior) and absent for emotion-per-speaker, stress counting, tempo and music temporal questions (≤ 0).",
"5. **The model knows when it is wrong better than its attention does.** A correctness probe on the final-position residual reaches AUC 0.80–0.87; the audio-attention",
"   mass reaches 0.56–0.65 per layer (0.67–0.78 with the paper's selected heads). Adaptive gating should use the residual, not attention.",
"6. **Where the errors are.** 102 of 1000 items are wrong in all five models, 417 right in all. Errors are mostly 'ignored' (audio leaves the wrong silence answer",
"   unchanged: 147–266 per model) and 'misheard' (58–81); 'audio hurt' is rare (31–61). Sub-categories wrong-in-all ≥ 17 %: music Temporal Reasoning 36 %, Emotion Flip",
"   30 %, Counting 28 %, Emotion State summarisation 25 %, Harmony 18 %, Rhythm & Tempo 17 %, Phonemic Stress 17 %. In these, probe−calibrated ≤ +2 and the pooled",
"   audio-token content probe is at or below the text prior: the information is not linearly present in the pooled stream, i.e. an encoding/pooling floor, not a readout gap.",
"",
"Implications for constructing contrasts: control the option-position prior first (calibrate letters or rotate options), otherwise 'audio steering' gains on",
"MMAU are indistinguishable from prior correction; replace silence by an in-domain reference (mean of other clips from the same source) to remove the 33–50 %",
"dataset-identity component; and for temporal / counting / per-speaker information, pooled or final-position deltas cannot carry it, so interventions have to act",
"on token-level, order-preserving representations inside the audio span (middle layers), not on the final position.",
"",
"## A. Delta composition by layer (fraction of delta variance explained, %)",
"",
"| model | layer | dataset id | task | log-dur | gold letter | predicted-letter change | cos(δ_i, mean δ) | PC1 share |", "|---|---|---|---|---|---|---|---|---|"]
for n, _ in TAGS:
    r = D[n]; L = len(r["r2"]["task"])
    for l in [L//4, L//2, 3*L//4, L-1]:
        out.append(f"| {n} | {l+1}/{L} | {r['r2']['dataset'][l]*100:.0f} | {r['r2']['task'][l]*100:.0f} | {r['r2']['logdur'][l]*100:.1f} | {r['r2']['gold'][l]*100:.1f} | {r['r2']['pred_change'][l]*100:.1f} | {r['cos_to_mean'][l]:.2f} | {r['pc1_frac'][l]:.2f} |")
out += ["", "## B. Letter prior, calibration and steering", "",
"| model | model acc | pred A / gold A (audio) | pred A (silence) | oracle A-bias acc | CV letter-calibration acc | last-layer steer β=2 raw acc / pred A | after calibration: steer β=0.5 / 1 / 2 |", "|---|---|---|---|---|---|---|---|"]
for n, _ in TAGS:
    r = D[n]; c = r["calibrated"]; ld = r["letter_dist"]; s2 = r["steer_last_layer"]["2"]; base = RO[n]["acc_model"]["audio"]
    out.append(f"| {n} | {base*100:.1f} | {ld['pred_audio'][0]} / {ld['gold'][0]} | {ld['pred_silence'][0]} | {r['oracle_A_bias']['acc']*100:.1f} (bias {r['oracle_A_bias']['bias']}) | {c['baseline']*100:.1f} | {s2['acc']*100:.1f} / {s2['pred_dist'][0]} | {c['steer_last_beta0.5']*100:.1f} / {c['steer_last_beta1']*100:.1f} / {c['steer_last_beta2']*100:.1f} |")
if os.path.exists("results/audit_delta_q2a_rot.json"):
    r = json.load(open("results/audit_delta_q2a_rot.json")); ld = r["letter_dist"]; c = r["calibrated"]
    import torch
    d = torch.load("cache/mmau_q2a_rot.pt", map_location="cpu", weights_only=False); g = torch.tensor([m["gold"] for m in d["meta"]]); ncs = torch.tensor([m["n_choices"] for m in d["meta"]])
    m8 = torch.arange(8)[None] < ncs[:, None]; acc = {k: float((d["LOG"][k].masked_fill(~m8, -1e9).argmax(1) == g).float().mean()) for k in d["LOG"]}
    out += ["", "### B2. Position-prior control: Qwen2-Audio with options rotated so the gold letter cycles uniformly over positions", "",
            f"gold letters {ld['gold'][:4]}; model acc audio {acc['audio']*100:.1f}, silence {acc['silence']*100:.1f}; predicted-A audio {ld['pred_audio'][0]}, silence {ld['pred_silence'][0]}.",
            "", "| β (last layer, audio−silence) | 0 | 0.5 | 1 | 2 | 3 | 4 | 8 |", "|---|---|---|---|---|---|---|---|",
            "| raw acc | " + f"{acc['audio']*100:.1f} | " + " | ".join(f"{r['steer_last_layer'][b]['acc']*100:.1f}" for b in ["0.5","1","2","3","4","8"]) + " |",
            "| calibrated acc | " + f"{c['baseline']*100:.1f} | " + " | ".join(f"{c[f'steer_last_beta{b}']*100:.1f}" for b in ["0.5","1","2","3","4","8"]) + " |",
            f"", f"Oracle single A-bias on rotated data: {r['oracle_A_bias']['acc']*100:.1f} (bias {r['oracle_A_bias']['bias']})."]
out += ["", "## C. Probe tables (from `audit_compare.py`)", "", cmp_txt.replace("## ", "### ")]
gap = subprocess.run([".venv/bin/python", "audit_gap_decomp.py"], capture_output=True, text=True).stdout
out += ["### 7. Readout-gap decomposition (nested audio probe vs model)", "", gap,
"## Caveats", "",
"* Probes are trained on 800 MMAU items per fold; with d = 3072–4096 they are a lower bound on linearly decodable information, and they can exploit dataset-specific",
"  regularities (position prior, option-text priors) that the model's generic readout does not. That is exactly why the letter-logit calibration control is the reference.",
"* The content probe maps to a 384-d sentence embedding of the option text and ranks options by cosine; it is a weaker instrument than the letter probe (58 % vs 71 % on the",
"  same final-position states) and should be read relative to its text-prior control (36.1 %) and across sub-categories, not in absolute terms.",
"* Mean-pooling over audio tokens destroys order and count information by construction; the near-zero content-probe results for temporal / counting questions say that",
"  such information is not in the pooled mean, not that it is absent from the token sequence.",
"* Sub-category n is 10–56; differences under ~10 points there are noise."]
open("results/AUDIT.md", "w").write("\n".join(out)); print("\n".join(out[:60]))
