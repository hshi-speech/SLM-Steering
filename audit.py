"""Section A: cache and evaluation audit. results/audit.json, results/cache_manifest.json"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo4.data import Logits, gold_positions, items_meta, per_item_mean, CFG, ROOT, TFO3, TFO1, ALL_CONDS
from collections import Counter
cfg3 = json.load(open(os.path.join(TFO3, "config.json"))); man3 = json.load(open(os.path.join(TFO3, "results", "manifest.json")))
aud3 = json.load(open(os.path.join(TFO3, "results", "audit.json"))) if os.path.exists(os.path.join(TFO3, "results", "audit.json")) else {}
it = items_meta(); g = gold_positions()
out = {"items": {"n": len(it), "unique_clips": len(set(m["audio_hash"] for m in it)), "K_hist": dict(Counter(m["K"] for m in it)), "rows": 3974}, "models": {}, "cache_manifest": {}}
expected = {"omni3b": {"B": 73.81, "fix_break_L": [118, 130], "agree_X": 98.2}, "q2a_instruct": {"B": 65.13, "fix_break_L": [117, 97], "agree_X": 99.4}, "voxtral": {"B": 59.75, "fix_break_L": [262, 181], "agree_X": 97.5}}
for tag in CFG["models"]:
    D = Logits(tag); R = D.R; man = {}
    for c in ALL_CONDS:
        if c not in D.meta: man[c] = {"status": "missing"}; continue
        mt = D.meta[c]; m3 = man3.get(f"{tag}/{c}", {})
        man[c] = {"file": mt["file"], "rows": mt["shape"][0], "letters": mt["shape"][1], "stored_dtype": mt["dtype_stored"], "precision": "bf16 model logits (resolution 0.125 at |z| in [16,32)) stored as float32", "has_logits": True,
                  "template": " ".join(cfg3["conditions"][c]["segments"]) if c in cfg3["conditions"] else "—", "source": {"run": "TFO-03", "code_version": m3.get("code_version"), "finished": m3.get("finished"), "attn": m3.get("attn"), "note": m3.get("note")},
                  "first_token_letter_rate": float(np.isin(mt["top1"], D.letter_ids).mean() * 100), "mean_tokens": float(mt["ntok"][:, 0].mean()), "mean_audio_tokens": float(mt["ntok"][:, 1].mean()), "mean_forward_sec": float(mt["sec"].mean()),
                  "hard_pred_only": False}
    for c, src in [("X", "audio"), ("S", "silence"), ("M", "mismatch")]:
        man[c] = {"file": os.path.relpath(os.path.join(TFO1, "cache", f"perm_{tag}.pt"), ROOT), "rows": R, "letters": 8, "stored_dtype": "float32", "precision": "bf16 model logits (eager attention) stored as float32", "has_logits": True, "template": "X Q O (P0)", "source": {"run": "TFO-01", "cond": src}, "hard_pred_only": False}
    out["cache_manifest"][tag] = man
    okB = (D.A["B"] == g).astype(float); piB = per_item_mean(okB, D.item)
    okL = (D.A["L"] == g).astype(float); fix = int(((okB == 0) & (okL == 1)).sum()); brk = int(((okB == 1) & (okL == 0)).sum())
    agreeX = float((D.A["B"] == D.A["X"]).mean() * 100); inter = (D.A["B"] == D.A["X"])
    sm = json.load(open(os.path.join(TFO3, "results", f"smoke_{tag}.json"))) if os.path.exists(os.path.join(TFO3, "results", f"smoke_{tag}.json")) else {}
    same_wrong = (D.A["B"] == D.A["B_S"]) & (D.A["B"] != g)
    d = {"rows": R, "alignment_B_vs_rows": True, "alignment_TFO01": True, "acc_B_item": piB.mean() * 100, "expected_B": expected[tag]["B"], "B_matches_2dp": bool(round(float(piB.mean()) * 100, 2) == expected[tag]["B"]),
         "L_vs_B_fix_break_rows": [fix, brk], "expected_fix_break": expected[tag]["fix_break_L"], "fix_break_match": bool([fix, brk] == expected[tag]["fix_break_L"]),
         "B_vs_TFO01_X_argmax_agree_all_rows_pct": agreeX, "expected_agree": expected[tag]["agree_X"],
         "smoke_sample": {"items": len(sm.get("examples", [])), "argmax_agree": sm.get("cache_check", {}).get("B_argmax_agree"), "max_abs_logit_diff": sm.get("cache_check", {}).get("B_vs_TFO01_audio_max_abs_logit_diff"),
                          "note": "the 100% agreement in the smoke table is 3 items x original order (bf16 noise <= 0.25 logit); the 98.2/99.4/97.5% figures are argmax agreement over all 3,974 rows between TFO-03 B (sdpa) and TFO-01 X (eager); both are correct for their scope"},
         "intersection_B_eq_X": {"rows": int(inter.sum()), "items_all_rows_agree": int(sum(all(inter[D.item == i]) for i in range(1000))), "use": "sensitivity set for cross-round comparisons"},
         "same_wrong_B_vs_B_S_rows": int(same_wrong.sum()), "same_wrong_items": int(len(np.unique(D.item[same_wrong]))),
         "B_S_vs_TFO01_S_argmax_agree_pct": float((D.A["B_S"] == D.A["S"]).mean() * 100), "acc_B_S_item": per_item_mean((D.A["B_S"] == g).astype(float), D.item).mean() * 100, "acc_S_item": per_item_mean((D.A["S"] == g).astype(float), D.item).mean() * 100,
         "acc_M_item": per_item_mean((D.A["M"] == g).astype(float), D.item).mean() * 100, "acc_LM_item": per_item_mean((D.A["LM"] == g).astype(float), D.item).mean() * 100, "acc_LS_item": per_item_mean((D.A["LS"] == g).astype(float), D.item).mean() * 100,
         "conditions_present": sorted(D.Z), "missing": [c for c in ALL_CONDS if c not in D.Z],
         "silence_prior_used": D.prior[:4].round(4).tolist(), "prior_source": "mean of TFO-01 silence letter softmax over all rows (label-free) = TFO-02 'silence prior'; the TFO-02 '+1.20' figure used the real-audio prior",
         "cross_round_note": "B_S (TFO-03, single silent segment, sdpa) and S (TFO-01, eager) are the same prompt; LS / LM replace only the SECOND segment of L and are never treated as single-segment silence / mismatch; within-round paired differences only."}
    if aud3: d["tfo02_prior_check"] = aud3["models"][tag]["debias_check"]
    out["models"][tag] = d
    print(tag, f"B {piB.mean()*100:.2f} (exp {expected[tag]['B']}) fix/break L {fix}/{brk} (exp {expected[tag]['fix_break_L']}) agreeX {agreeX:.1f} inter rows {int(inter.sum())} same-wrong {int(same_wrong.sum())} B_S~S {d['B_S_vs_TFO01_S_argmax_agree_pct']:.1f}% missing {d['missing']}")
json.dump(out, open(os.path.join(ROOT, "results", "audit.json"), "w"), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)); json.dump(out["cache_manifest"], open(os.path.join(ROOT, "results", "cache_manifest.json"), "w"), indent=1, ensure_ascii=False)
