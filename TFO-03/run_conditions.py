"""Run TFO-03 conditions for one model over all 3,974 rows. Resume-able per condition (checkpoint every --ckpt rows).
cache/cond_<tag>_<cond>.npz: LOG (R,8) native letter logits, TOP1 (R,), NTOK (R,2), SEC (R,). results/manifest.json is updated per condition."""
import sys, os, json, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo3.common import CFG, items, pairing, table, load_audio, rows_for, masked_argmax, CONDS, LETTERS, ROOT, code_version
from tfo3.prompts import segments_for, NeutralPicker
from tfo3.models import load

PRIORITY = ["B", "FQ", "RQ", "L", "RR", "F", "FN", "LS", "LM", "LN", "B_S", "FQ_S", "RQ_S", "XNSQO"]
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--conds", default=",".join(PRIORITY)); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--ckpt", type=int, default=500)
args = ap.parse_args(); conds = [c for c in args.conds.split(",") if c]; assert all(c in CONDS for c in conds), conds
MAN = os.path.join(ROOT, "results", "manifest.json")
def manifest_update(key, rec):
    m = json.load(open(MAN)) if os.path.exists(MAN) else {}
    m[key] = rec; json.dump(m, open(MAN, "w"), indent=1, ensure_ascii=False)

t0 = time.time(); ad = load(args.tag); tok = ad.processor.tokenizer; lid_t = torch.tensor(ad.letter_ids(), device="cuda"); lset = set(ad.letter_ids())
it = items(); pr = pairing(args.tag); ctx = table().column("context").to_pylist(); rows = rows_for(); picker = NeutralPicker(tok)
if args.limit: rows = [r for r in rows if r["item"] < args.limit]
R = len(rows); print(f"loaded {CFG['models'][args.tag]['hf']} in {time.time()-t0:.0f}s; {R} rows; conds {conds}", flush=True)
wavs = {}
def wav_of(i):
    if i not in wavs: wavs[i] = load_audio(ctx[i]["bytes"])
    return wavs[i]
for cond in conds:
    suffix = f"_lim{args.limit}" if args.limit else ""
    final = os.path.join(ROOT, "cache", f"cond_{args.tag}_{cond}{suffix}.npz"); part = os.path.join(ROOT, "cache", f"partial_{args.tag}_{cond}{suffix}.npz")
    if os.path.exists(final): print(f"[{cond}] done already, skipping", flush=True); continue
    LOG = np.zeros((R, 8), np.float32); TOP1 = np.zeros(R, np.int64); NTOK = np.zeros((R, 2), np.int32); SEC = np.zeros(R, np.float32); start = 0
    if os.path.exists(part):
        z = np.load(part); start = int(z["done"]); LOG[:start] = z["LOG"][:start]; TOP1[:start] = z["TOP1"][:start]; NTOK[:start] = z["NTOK"][:start]; SEC[:start] = z["SEC"][:start]
        print(f"[{cond}] resuming at row {start}", flush=True)
    torch.cuda.reset_peak_memory_stats(); t1 = time.time(); first_text = None
    for ri in range(start, R):
        rw = rows[ri]; m = it[rw["item"]]; shown = [m["choices"][p] for p in rw["perm"]]
        wav = wav_of(rw["item"]); sil = np.zeros_like(wav); mis = wav_of(pr[rw["item"]]["donor"]); neutral = picker.pick(m["question"])[0]
        seg = segments_for(cond, m["question"], shown, wav, sil, mis, neutral)
        inp = ad.inputs(seg)
        lg, top1, ntok, naud, dt = ad.forward_letters(inp, lid_t)
        LOG[ri] = lg; TOP1[ri] = top1; NTOK[ri] = (ntok, naud); SEC[ri] = dt
        if first_text is None:
            ids = inp["input_ids"][0]; first_text = tok.decode([int(x) for x in ids.tolist() if x != ad.audio_token_id])
        if (ri + 1) % args.ckpt == 0 or ri == R - 1:
            np.savez(part, LOG=LOG, TOP1=TOP1, NTOK=NTOK, SEC=SEC, done=ri + 1)
            el = time.time() - t1; g = np.array([r["gold_pos"] for r in rows[:ri + 1]]); Ks = np.array([r["K"] for r in rows[:ri + 1]])
            pred = np.array([masked_argmax(LOG[k], Ks[k]) for k in range(ri + 1)])
            print(f"[{cond}] {ri+1}/{R} {el/(ri+1-start):.3f}s/row eta {el/(ri+1-start)*(R-ri-1)/60:.1f} min  running row-acc {float((pred==g).mean()):.4f} letter-rate {float(np.isin(TOP1[:ri+1], list(lset)).mean()):.4f}", flush=True)
    peak = torch.cuda.max_memory_allocated() / 1e9
    np.savez(final, LOG=LOG, TOP1=TOP1, NTOK=NTOK, SEC=SEC, rows_item=np.array([r["item"] for r in rows]), rows_r=np.array([r["r"] for r in rows]))
    if os.path.exists(part): os.remove(part)
    manifest_update(f"{args.tag}/{cond}{suffix}", {"status": "done", "rows": R, "mean_forward_sec": float(SEC.mean()), "wall_min": (time.time() - t1) / 60, "peak_mem_GB": peak, "mean_tokens": float(NTOK[:, 0].mean()), "mean_audio_tokens": float(NTOK[:, 1].mean()),
                                              "first_token_letter_rate": float(np.isin(TOP1, list(lset)).mean()), "code_version": code_version(), "attn": "sdpa", "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "example_text_row0": first_text})
    print(f"[{cond}] saved {final} peak {peak:.1f} GB", flush=True)
print("all done", flush=True)
