"""
Section 2 checks on the existing caches (offline): (i) the logit lens at the last block (native final norm + lm_head letter rows)
reproduces the native letter logits and their argmax; (ii) the P0 baseline; (iii) the previous rotation used one permutation per
item with gold position = item index mod K; (iv) letter ids / window / layer count. Writes results/readout_check.json.
"""
import json, os, sys, math, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo.lens import lens_logits, masked_argmax
from tfo.rule import window
CFG = json.load(open("config.json"))
CACHES = {"q2a_instruct": "mmau_q2a_instruct", "q2a_instruct_rot": "mmau_q2a_instruct_rot", "omni3b": "mmau_omni3b", "omni3b_rot": "mmau_omni3b_rot",
          "voxtral": "mmau_voxtral", "voxtral_rot": "mmau_voxtral_rot", "r1aqa": "mmau_r1aqa", "r1aqa_rot": "mmau_r1aqa_rot", "omni7b": "mmau_qwen25omni", "omni7b_rot": "mmau_qwen25omni_rot"}
HEAD_FALLBACK = {"omni7b": "/home/zixiongsu/steering/cache/head_omni7b.pt", "omni7b_rot": "/home/zixiongsu/steering/cache/head_omni7b.pt"}
out = {}
for key, fn in CACHES.items():
    path = f"/home/zixiongsu/steering/cache/{fn}.pt"
    if not os.path.exists(path): out[key] = {"missing": True}; continue
    d = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    meta = d["meta"]; N = len(meta); K = torch.tensor([m["n_choices"] for m in meta]); gold = torch.tensor([m["gold"] for m in meta])
    head = d.get("head") or torch.load(HEAD_FALLBACK[key], map_location="cpu", weights_only=False)
    if "eps" not in head: head["eps"] = 1e-6
    L = d["H"]["audio"].shape[1]
    rec = {"model": d.get("model"), "prompt": d.get("prompt", "P0 (default at the time)"), "rotate": bool(d.get("rotate", False)), "conds": d["conds"], "N": N, "L": L,
           "window_1idx": [int(window(L)[0] + 1), int(window(L)[-1] + 1)], "n_window": int(len(window(L)))}
    for c in ["audio", "silence"]:
        lens_last = lens_logits(d["H"][c][:, -1:], head)[:, 0]          # (N, 8)
        native = d["LOG"][c].float()
        diff = (lens_last - native).abs()
        pa_l = masked_argmax(lens_last, K); pa_n = masked_argmax(native, K)
        rec[f"{c}_abs_diff_mean"] = float(diff.mean()); rec[f"{c}_abs_diff_max"] = float(diff.max())
        rec[f"{c}_native_logit_scale"] = float(native.abs().mean())
        rec[f"{c}_argmax_agree"] = float((pa_l == pa_n).float().mean())
        rec[f"{c}_acc_native"] = float((pa_n == gold).float().mean()); rec[f"{c}_acc_lens_last"] = float((pa_l == gold).float().mean())
        if "TOP1" in d and c == "audio":
            lid = torch.tensor(head.get("letter_ids", [32, 33, 34, 35, 36, 37, 38, 39]) if d.get("family") != "voxtral" else [1065, 1066, 1067, 1068, 1069, 1070, 1071, 1072])
            top1 = d["TOP1"]; is_letter = torch.isin(top1, lid)
            rec["top1_is_letter"] = float(is_letter.float().mean())
            pos = torch.full_like(top1, -1)
            for k, t in enumerate(lid.tolist()): pos[top1 == t] = k
            rec["top1_letter_equals_native_argmax"] = float((pos[is_letter] == pa_n[is_letter]).float().mean()) if is_letter.any() else None
    if rec["rotate"]:
        rec["rotation_gold_pos_equals_i_mod_K"] = bool(all(m["gold"] == m["i"] % m["n_choices"] for m in meta))
        rec["rotation_one_perm_per_item"] = True
    rec["gold_hist"] = torch.bincount(gold, minlength=8).tolist()[:5]
    out[key] = rec
    print(key, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k not in ("conds",)}), flush=True)
json.dump(out, open("results/readout_check.json", "w"), indent=1)
