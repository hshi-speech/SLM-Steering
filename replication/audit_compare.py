"""Cross-model summary of the information audit (readout-gap probes + content probes + error taxonomy)."""
import json, numpy as np, collections, sys
TAGS = [("Qwen2-Audio-7B-Instruct", "q2a_instruct", "q2a_instruct"), ("R1-AQA", "r1aqa", "r1aqa"), ("Qwen2.5-Omni-7B", "qwen25omni", "omni7b"),
        ("Qwen2.5-Omni-3B", "omni3b", "omni3b"), ("Voxtral-Mini-3B", "voxtral", "voxtral")]
RO, CO = {}, {}
for name, rt, ct in TAGS:
    try: RO[name] = json.load(open(f"results/audit_readout_{rt}.json"))
    except FileNotFoundError: pass
    try: CO[name] = json.load(open(f"results/audit_content_{ct}.json"))
    except FileNotFoundError: pass
pct = lambda x: f"{100*x:.1f}"
out = []
out.append("## 1. Readout gap at the final position (gold-letter probes, 5-fold nested CV, %)\n")
out.append("| model | model acc | calib: letter logits | calib: audio+silence logits | probe audio (last layer) | probe audio (best, nested) | probe silence | probe delta (audio-sil) | lens peak (layer) | correctness AUC probe / attn |")
out.append("|---|---|---|---|---|---|---|---|---|---|")
for name in RO:
    r = RO[name]; L = r["L"]; lens = np.array(r["logit_lens"])
    att = max(r.get("att_mass_auc", [float("nan")]))
    out.append(f"| {name} | {pct(r['acc_model']['audio'])} | {pct(r['calib']['logits_audio'])} | {pct(r['calib']['logits_audio_silence'])} | {pct(r['probe']['audio'][-1])} | "
               f"{pct(r['nested']['audio']['acc'])} (L{collections.Counter(k for k,_ in r['nested']['audio']['chosen']).most_common(1)[0][0]}) | {pct(r['nested']['silence']['acc'])} | {pct(r['nested']['delta_sil']['acc'])} | "
               f"{pct(lens.max())} (L{int(lens.argmax())}) | {max(r['correctness_auc']['audio']):.2f} / {att:.2f} |")
from scipy.stats import binomtest
def mcnemar(a, b):
    n01 = int((a & ~b).sum()); n10 = int((~a & b).sum()); return (n01, n10, binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)
out.append("\nRepresentation probe (audio, nested) vs letter-logit calibration, McNemar: " + "; ".join(
    f"{n}: probe-only {mcnemar(np.array(RO[n]['per_example']['audio']['nested'])==np.array(RO[n]['gold']), np.array(RO[n]['per_example']['logits_audio']['nested'])==np.array(RO[n]['gold']))[0]} / calib-only {mcnemar(np.array(RO[n]['per_example']['audio']['nested'])==np.array(RO[n]['gold']), np.array(RO[n]['per_example']['logits_audio']['nested'])==np.array(RO[n]['gold']))[1]}, p={mcnemar(np.array(RO[n]['per_example']['audio']['nested'])==np.array(RO[n]['gold']), np.array(RO[n]['per_example']['logits_audio']['nested'])==np.array(RO[n]['gold']))[2]:.3f}" for n in RO))
out.append("\nSilence-condition model acc: " + ", ".join(f"{n} {pct(RO[n]['acc_model']['silence'])}" for n in RO))
out.append("\n## 2. Per task: model vs probe (nested, %)\n")
out.append("| model | task | n | model audio | model silence | probe audio | probe silence | probe delta | calib logits |")
out.append("|---|---|---|---|---|---|---|---|---|")
for name in RO:
    for t, row in RO[name]["task_table"].items():
        out.append(f"| {name} | {t} | {row['n']} | {pct(row['model_audio'])} | {pct(row['model_silence'])} | {pct(row['probe_audio'])} | {pct(row['probe_silence'])} | {pct(row['probe_delta_sil'])} | {pct(row['probe_logits_audio'])} |")
if CO:
    out.append("\n## 3. Content probes: option ranking via e5 embedding of the gold option (%, chance = mean 1/K)\n")
    out.append("| model | chance | question-cosine (no audio, no learning) | audio tokens mean | audio tokens last | text positions mean | final (audio) | final (silence) | final delta | concat tokens+final | model acc | task-domain from audio tokens | source-dataset from audio tokens |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, c in CO.items():
        n = c["nested"]
        out.append(f"| {name} | {pct(c['chance'])} | {pct(c['question_cosine_acc'])} | {pct(n['audio_tokens_mean']['acc'])} | {pct(n['audio_tokens_last']['acc'])} | {pct(n['text_mean']['acc'])} | "
                   f"{pct(n['final_audio']['acc'])} | {pct(n['final_silence']['acc'])} | {pct(n['final_delta']['acc'])} | {pct(c['concat_acc'])} | {pct(c['model_acc'])} | "
                   f"{pct(max(c['nuisance']['task']['acc_by_layer']))} | {pct(max(c['nuisance']['dataset']['acc_by_layer']))} (maj {pct(c['nuisance']['dataset']['majority'])}) |")
# error taxonomy
out.append("\n## 4. Error taxonomy (audio vs silence predictions, counts / 1000)\n")
out.append("| model | both right | fixed by audio | audio hurt | ignored (same wrong letter) | misheard (changed, still wrong) |")
out.append("|---|---|---|---|---|---|")
for name in RO:
    t = RO[name]["taxonomy"]; out.append(f"| {name} | {t.get('both_right',0)} | {t.get('fixed_by_audio',0)} | {t.get('audio_hurt',0)} | {t.get('ignored',0)} | {t.get('misheard',0)} |")
# cross-model consensus and per-subcategory classification
names = list(RO); subs = np.array(RO[names[0]]["meta_sub"]); gold = np.array(RO[names[0]]["gold"])
corr = np.stack([np.array(RO[n]["pred_audio"]) == gold for n in names])  # (M, N)
nright = corr.sum(0)
out.append(f"\n## 5. Cross-model consensus: examples right in k of {len(names)} models\n")
out.append("| k | " + " | ".join(str(k) for k in range(len(names)+1)) + " |"); out.append("|---|" + "---|"*(len(names)+1))
out.append("| count | " + " | ".join(str(int((nright==k).sum())) for k in range(len(names)+1)) + " |")
out.append("\n## 6. Per sub-category (means over the five models; n per sub-category is 10-56, so treat ±10 points as noise)\n")
out.append("Columns: majority-letter = accuracy of always answering the most frequent gold letter of that sub-category (position prior); "
           "model = accuracy with audio; model−sil = model(audio) − model(silence), the audio contribution the model actually uses; calib = CV letter-bias-calibrated model; "
           "probe aud/sil = gold-letter probe on the final-position representation (audio / silence); probe aud−sil = linearly decodable audio contribution; "
           "probe−calib = audio-representation probe minus calibrated model (information at the final position beyond the readout); "
           "tokens−text = question-free audio-token content probe minus the learned text-prior control (q_e5); wrong-all = share of examples wrong in all five models; "
           "hurt/ignored/misheard = shares among errors (summed over models).\n")
out.append("| task | sub-category | n | majority-letter | model | model−sil | calib | probe aud | probe sil | probe aud−sil | probe−calib | tokens−text | wrong-all | hurt | ignored | misheard | verdict |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
rows = []
for s in sorted(set(subs)):
    m = subs == s; n = int(m.sum()); task = RO[names[0]]["sub_table"][s]["task"]
    maj = collections.Counter(gold[m].tolist()).most_common(1)[0][1] / n
    g = lambda key, src=RO: np.mean([src[nm]["sub_table"][s][key] for nm in src])
    model, msil, calib, pa, ps = g("model_audio"), g("model_silence"), g("probe_logits_audio"), g("probe_audio"), g("probe_silence")
    tok = np.mean([CO[nm]["sub_table"][s]["audio_tokens_mean"] - CO[nm]["sub_table"][s]["question_e5"] for nm in CO]) if CO else float("nan")
    allwrong = float((nright[m] == 0).mean())
    tx = collections.Counter(); [tx.update(RO[nm]["taxonomy_sub"][s]) for nm in names]
    errs = tx["audio_hurt"] + tx["ignored"] + tx["misheard"] or 1
    if model >= 0.75: verdict = "solved"
    elif pa - calib >= 0.08: verdict = "audio info at final pos not read out"
    elif ps >= model: verdict = "prior-limited (text-only probe ≥ model)"
    elif tok >= 0.10 and model - msil < 0.15: verdict = "content in audio tokens, weakly used"
    elif allwrong >= 0.20 and pa - ps < 0.08 and tok < 0.08: verdict = "absent / perceptual floor"
    else: verdict = "mixed"
    rows.append((task, s, n, maj, model, model - msil, calib, pa, ps, pa - ps, pa - calib, tok, allwrong, tx["audio_hurt"]/errs, tx["ignored"]/errs, tx["misheard"]/errs, verdict))
for r in sorted(rows, key=lambda r: (r[0], r[4])):
    out.append(f"| {r[0]} | {r[1]} | {r[2]} | {pct(r[3])} | {pct(r[4])} | {r[5]*100:+.1f} | {pct(r[6])} | {pct(r[7])} | {pct(r[8])} | {r[9]*100:+.1f} | {r[10]*100:+.1f} | {r[11]*100:+.1f} | {pct(r[12])} | {pct(r[13])} | {pct(r[14])} | {pct(r[15])} | {r[16]} |")
txt = "\n".join(out); open("results/AUDIT.md", "w").write(txt); print(txt)
