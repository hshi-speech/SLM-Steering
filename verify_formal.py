"""Alignment checks for a formal perm cache: lens-last vs native, r=0 rows vs the original cache, old-rotation rows vs the old rotated cache, pairing sanity."""
import json, sys, os, torch, numpy as np, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo.lens import lens_logits, masked_argmax
tag = sys.argv[1]; OLD = {"q2a_instruct": ("mmau_q2a_instruct", "mmau_q2a_instruct_rot"), "omni3b": ("mmau_omni3b", "mmau_omni3b_rot"), "voxtral": ("mmau_voxtral", "mmau_voxtral_rot")}[tag]
d = torch.load(f"cache/perm_{tag}.pt", map_location="cpu", weights_only=False, mmap=True)
rows = d["rows"]; R = len(rows); K = torch.tensor([r["K"] for r in rows]); gold = torch.tensor([r["gold_pos"] for r in rows]); item = torch.tensor([r["item"] for r in rows]); rr = torch.tensor([r["r"] for r in rows])
out = {"tag": tag, "rows": R, "items": len(d["meta"]), "conds": d["conds"], "rows_per_K": dict(collections.Counter(r["K"] for r in rows))}
for c in d["conds"]:
    nat = d["LOG"][c].float(); on = d["LENS"][c][:, -1].float(); off = lens_logits(d["H"][c][:, -1:], d["head"])[:, 0]
    pn = masked_argmax(nat, K); po = masked_argmax(on, K); pf = masked_argmax(off, K)
    out[c] = {"acc_native": float((pn == gold).float().mean() * 100), "acc_lens_online": float((po == gold).float().mean() * 100), "acc_lens_fp16H": float((pf == gold).float().mean() * 100),
              "argmax_agree_online": float((pn == po).float().mean()), "argmax_agree_fp16H": float((pn == pf).float().mean()),
              "abs_diff_online_mean": float((nat - on).abs().mean()), "abs_diff_online_max": float((nat - on).abs().max()), "abs_diff_fp16H_mean": float((nat - off).abs().mean())}
    lid = torch.tensor(d["head"]["letter_ids"]); t1 = d["TOP1"][c]; isl = torch.isin(t1, lid); pos = torch.full_like(t1, -1)
    for k, t in enumerate(lid.tolist()): pos[t1 == t] = k
    out[c]["top1_is_letter"] = float(isl.float().mean()); out[c]["top1_letter_equals_native_argmax"] = float((pos[isl] == pn[isl]).float().mean())
o = torch.load(f"/home/zixiongsu/steering/cache/{OLD[0]}.pt", map_location="cpu", weights_only=False, mmap=True); ro = torch.load(f"/home/zixiongsu/steering/cache/{OLD[1]}.pt", map_location="cpu", weights_only=False, mmap=True)
m0 = rr == 0; out["r0_vs_original_cache"] = {c: float((d["LOG"][c][m0] - o["LOG"][c][item[m0]]).abs().max()) for c in ["audio", "silence"]}
old_r = torch.tensor([(o["meta"][i]["gold"] - ro["meta"][i]["gold"]) % o["meta"][i]["n_choices"] for i in range(len(o["meta"]))])  # original gold - rotated gold
mo = rr == old_r[item]; out["oldrot_rows_vs_rot_cache"] = {"n_rows": int(mo.sum()), **{c: float((d["LOG"][c][mo] - ro["LOG"][c][item[mo]]).abs().max()) for c in ["audio", "silence"]}}
pr = d["pairing"]; out["pairing"] = {"same_task": all(p["task"] == d["meta"][p["donor"]]["task"] for p in pr), "same_hash": sum(p["audio_hash"] == p["donor_hash"] for p in pr),
                                     "same_dataset_frac": float(np.mean([p["dataset"] == p["donor_dataset"] for p in pr])), "median_abs_log_dur_ratio": float(np.median([abs(np.log(p["dur"] / p["donor_dur"])) for p in pr])),
                                     "frac_dur_within_10pct": float(np.mean([abs(np.log(p["dur"] / p["donor_dur"])) < 0.1 for p in pr])), "unique_donors": len(set(p["donor"] for p in pr))}
out["ntok_audio_vs_mismatch_equal_frac"] = float((d["NTOK"]["audio"][:, 1] == d["NTOK"]["mismatch"][:, 1]).float().mean())
json.dump([{k: (str(v) if not isinstance(v, (int, float)) else v) for k, v in p.items()} for p in pr], open(f"results/pairing_{tag}.json", "w"))
json.dump(out, open(f"results/formal_check_{tag}.json", "w"), indent=1); print(json.dumps(out, indent=None)[:1500])
