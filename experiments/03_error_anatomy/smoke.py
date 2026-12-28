"""Smoke test: audio forward reproduces TFO-01 logits; text-only forward works; caption generation speed."""
import sys, time, json, numpy as np, torch
sys.path.insert(0, "/home/zixiongsu/steering/TFO-02")
from tfo2 import models as M
from tfo2.common import CFG, items, table, build_text, load_audio, load_perm_logits, LETTERS

tag = sys.argv[1]; attn = sys.argv[2] if len(sys.argv) > 2 else "sdpa"
ad = M.load(tag, CFG, attn=attn); lid = torch.tensor(ad.letter_ids(), device="cuda")
it = items(); tb = table(); P = load_perm_logits(tag)
print("attn", attn, "audio_tower", type(ad.audio_tower).__name__, flush=True)
for i in [0, 1]:
    row = {k: tb.column(k)[i].as_py() for k in ["context", "instruction", "choices"]}
    wav = load_audio(row["context"]["bytes"]); text = build_text(row["instruction"], list(row["choices"]))
    inp = ad.to_cuda(ad.inputs(text, wav))
    with torch.inference_mode(): out = ad.model(**inp, use_cache=False, return_dict=True)
    lg = out.logits[0, -1, lid].float().cpu().numpy()
    ref = P["LOG"]["audio"][[r["row"] for r in P["rows"] if r["item"] == i and r["r"] == 0][0]]
    print(f"item {i}: audio letter logits {np.round(lg[:4],2)} vs TFO-01 {np.round(ref[:4],2)} max|d|={np.abs(lg-ref).max():.3f}", flush=True)
    inp_t = ad.to_cuda(ad.inputs_text(text))
    with torch.inference_mode(): out_t = ad.model(**inp_t, use_cache=False, return_dict=True)
    print(f"   text-only letter logits {np.round(out_t.logits[0,-1,lid].float().cpu().numpy()[:4],2)}  n_tokens={inp_t['input_ids'].shape[1]}", flush=True)
    t0 = time.time()
    cap = ad.generate(ad.inputs(CFG["part2_caption"]["stage1_agnostic"], wav), max_new_tokens=160)
    print(f"   caption ({time.time()-t0:.1f}s, {len(cap.split())} words): {cap[:300]!r}", flush=True)
    t0 = time.time()
    cap2 = ad.generate(ad.inputs(CFG["part2_caption"]["stage1_aware"].format(question=row["instruction"]), wav), max_new_tokens=160)
    print(f"   aware caption ({time.time()-t0:.1f}s): {cap2[:300]!r}", flush=True)
    print("   gold:", it[i]["choices"][it[i]["gold_orig"]], "| question:", row["instruction"][:100])
print("mem GB", torch.cuda.max_memory_allocated() / 1e9)
