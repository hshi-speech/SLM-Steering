"""Label-free small-batch check before the full run: templates, token order, audio placeholder expansion, position ids, masks,
truncation, first-token letter rate, cost; and B / B_S against the TFO-01 cache. results/smoke_<tag>.json"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo3.common import CFG, items, pairing, table, load_audio, rows_for, load_perm_logits, masked_argmax, CONDS, LETTERS, ROOT
from tfo3.prompts import segments_for, NeutralPicker, N_BANK, n_tokens
from tfo3.models import load

tag = sys.argv[1]; n_items = int(sys.argv[2]) if len(sys.argv) > 2 else 3
ad = load(tag); tok = ad.processor.tokenizer; lid = ad.letter_ids(); lid_t = torch.tensor(lid, device="cuda"); lset = set(lid)
it = items(); pr = pairing(tag); tb = table(); ctx = tb.column("context").to_pylist()
P = load_perm_logits(tag); rows = rows_for(); assert [ (r["item"], r["r"]) for r in rows ] == [ (r["item"], r["r"]) for r in P["rows"] ]
picker = NeutralPicker(tok)
qlens = [n_tokens(tok, m["question"]) for m in it]
out = {"tag": tag, "model": CFG["models"][tag]["hf"], "n_bank_token_lengths": picker.lens, "question_token_length": {"min": int(min(qlens)), "p50": float(np.median(qlens)), "mean": float(np.mean(qlens)), "p90": float(np.percentile(qlens, 90)), "max": int(max(qlens))},
       "neutral_pick_abs_diff_mean": float(np.mean([abs(picker.pick(m["question"])[1] - picker.pick(m["question"])[2]) for m in it])),
       "model_max_length": int(getattr(tok, "model_max_length", -1)), "examples": [], "cache_check": {}}
wav_cache = {}
def wav_of(i):
    if i not in wav_cache: wav_cache[i] = load_audio(ctx[i]["bytes"])
    return wav_cache[i]
torch.cuda.reset_peak_memory_stats()
rows0 = [r for r in rows if r["r"] == 0][:n_items]
dB, dS, agree = [], [], []
for rw in rows0:
    m = it[rw["item"]]; shown = [m["choices"][p] for p in rw["perm"]]; wav = wav_of(rw["item"]); sil = np.zeros_like(wav); mis = wav_of(pr[rw["item"]]["donor"])
    neutral, nl, ql = picker.pick(m["question"])
    ex = {"item": rw["item"], "dur": m["dur"], "question_tokens": ql, "neutral": neutral, "neutral_tokens": nl, "conds": {}}
    for cond in CONDS:
        seg = segments_for(cond, m["question"], shown, wav, sil, mis, neutral)
        inp = ad.inputs(seg); ids = inp["input_ids"][0]; T = ids.numel()
        am = inp["attention_mask"][0] if "attention_mask" in inp else torch.ones(T)
        pos = ad.position_ids(inp)
        if pos.dim() == 3: pos_ok = bool((pos[0] == pos[1]).all() and (pos[0] == pos[2]).all() and (pos[0, 0] == torch.arange(T)).all()); pos_desc = "3-D M-RoPE, all axes equal and sequential" if pos_ok else "NOT sequential"
        else: pos_ok = bool((pos[0] == torch.arange(T)).all()); pos_desc = "1-D sequential" if pos_ok else "NOT sequential"
        toks = tok.convert_ids_to_tokens(ids.tolist()); amask = (ids == ad.audio_token_id)
        # run-length structure
        runs = []; cur = None; n = 0
        for t, a in zip(toks, amask.tolist()):
            k = "AUDIO" if a else "text"
            if k == cur: n += 1
            else:
                if cur is not None: runs.append([cur, n])
                cur, n = k, 1
        runs.append([cur, n])
        text_tokens = tok.decode([int(x) for x, a in zip(ids.tolist(), amask.tolist()) if not a])
        lg, top1, ntok, naud, dt = ad.forward_letters(inp, lid_t)
        pred = masked_argmax(lg, rw["K"])
        feats = inp["input_features"].shape if "input_features" in inp else None
        ex["conds"][cond] = {"n_tokens": T, "n_audio_tokens": int(naud), "n_audio_segments": int(sum(1 for r in runs if r[0] == "AUDIO")), "input_features_shape": list(feats) if feats is not None else None,
                             "attention_mask_all_ones": bool((am == 1).all()), "position_ids": pos_desc, "truncated": bool(T >= out["model_max_length"] > 0), "runs": runs,
                             "text_decoded": text_tokens, "pred": LETTERS[pred], "top1_is_letter": top1 in lset, "top1_token": tok.convert_ids_to_tokens([top1])[0], "seconds": round(dt, 4),
                             "letter_logits": [round(float(x), 3) for x in lg[:rw["K"]]]}
        if cond == "B":
            from tfo3.common import build_QO
            Q_, O_ = build_QO(m["question"], shown); ex["B_text_contains_P0_exactly"] = (Q_ + "\n" + O_) in text_tokens
            ref = P["LOG"]["audio"][rw["row"]]; dB.append(float(np.abs(lg[:rw["K"]] - ref[:rw["K"]]).max())); agree.append(pred == masked_argmax(ref, rw["K"]))
        if cond == "B_S":
            ref = P["LOG"]["silence"][rw["row"]]; dS.append(float(np.abs(lg[:rw["K"]] - ref[:rw["K"]]).max()))
    out["examples"].append(ex)
out["cache_check"] = {"B_text_contains_P0_exactly": [e.get("B_text_contains_P0_exactly") for e in out["examples"]], "B_vs_TFO01_audio_max_abs_logit_diff": dB, "B_argmax_agree": agree, "B_S_vs_TFO01_silence_max_abs_logit_diff": dS, "attn_impl": "sdpa (TFO-01 used eager)"}
out["peak_mem_GB"] = torch.cuda.max_memory_allocated() / 1e9
json.dump(out, open(os.path.join(ROOT, "results", f"smoke_{tag}.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps({"qlen": out["question_token_length"], "bank": out["n_bank_token_lengths"], "cache_check": out["cache_check"], "peak_GB": out["peak_mem_GB"]}, indent=1))
for ex in out["examples"][:1]:
    for c, v in ex["conds"].items(): print(c, v["n_tokens"], v["n_audio_tokens"], v["runs"], v["position_ids"], v["pred"], v["top1_token"], v["seconds"]); print("   ", repr(v["text_decoded"][:400]))
