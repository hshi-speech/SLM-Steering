"""Decompose the readout gap: among examples the nested audio-probe gets right and the model gets wrong, how many are
also right under the silence-probe (text-prior / calibration knowledge) vs. right only with audio (audio information the
readout misses)? Also the reverse (model right, probe wrong)."""
import json, numpy as np, collections
TAGS = [("Qwen2-Audio-7B-Instruct", "q2a_instruct"), ("R1-AQA", "r1aqa"), ("Qwen2.5-Omni-7B", "qwen25omni"), ("Qwen2.5-Omni-3B", "omni3b"), ("Voxtral-Mini-3B", "voxtral")]
print("| model | probe✓ model✗ | of which silence-probe✓ (prior) | of which delta-probe✓ (audio) | of which neither | model✓ probe✗ | net | by task: probe✓model✗ speech/sound/music |")
print("|---|---|---|---|---|---|---|---|")
for name, t in TAGS:
    try: r = json.load(open(f"results/audit_readout_{t}.json"))
    except FileNotFoundError: continue
    gold = np.array(r["gold"]); pm = np.array(r["pred_audio"]); pa = np.array(r["per_example"]["audio"]["nested"])
    ps = np.array(r["per_example"]["silence"]["nested"]); pd = np.array(r["per_example"]["delta_sil"]["nested"]); task = np.array(r["meta_task"])
    fix = (pa == gold) & (pm != gold); brk = (pa != gold) & (pm == gold)
    prior = fix & (ps == gold); aud = fix & (pd == gold) & ~(ps == gold); neither = fix & ~(ps == gold) & ~(pd == gold)
    bt = {k: int((fix & (task == k)).sum()) for k in ["speech", "sound", "music"]}
    print(f"| {name} | {int(fix.sum())} | {int(prior.sum())} | {int(aud.sum())} | {int(neither.sum())} | {int(brk.sum())} | {int(fix.sum()-brk.sum()):+d} | {bt['speech']}/{bt['sound']}/{bt['music']} |")
