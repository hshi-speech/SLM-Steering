"""Part 2 stage 2: text-only answering by --target model on (caption + P0 prompt) for every source model's captions (agnostic & aware) and on the
P0 prompt alone (no caption = pure text prior). All K rotations per item. Writes results/textans_<target>__<source>_<variant>.npz"""
import sys, os, json, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo2 import models as M
from tfo2.common import CFG, items, table, build_text, ROOT

ap = argparse.ArgumentParser(); ap.add_argument("--target", required=True); ap.add_argument("--sources", default="q2a_instruct,omni3b,voxtral"); ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
it = items(); tb = table(); qs = tb.column("instruction").to_pylist(); chs = tb.column("choices").to_pylist()
N = len(it) if args.limit <= 0 else min(args.limit, len(it))
ad = M.load(args.target, CFG, attn="sdpa"); lid = torch.tensor(ad.letter_ids(), device="cuda")
runs = [("none", "none")] + [(s, v) for s in args.sources.split(",") for v in ["agnostic", "aware"]]
PREFIX = "A listener described the audio clip as follows:\n{caption}\n\n"
for src, variant in runs:
    out_path = os.path.join(ROOT, "results", f"textans_{args.target}__{src}_{variant}.npz")
    if os.path.exists(out_path): print("exists", out_path); continue
    caps = {}
    if src != "none":
        p = os.path.join(ROOT, "results", f"captions_{src}_{variant}.jsonl")
        if not os.path.exists(p): print("missing captions", p); continue
        for l in open(p):
            r = json.loads(l); caps[r["audio_hash"] if variant == "agnostic" else r["item"]] = r["caption"]
    rows = []; LOG = []; t0 = time.time()
    for i in range(N):
        K = it[i]["K"]; ch = list(chs[i])
        key = it[i]["audio_hash"] if variant == "agnostic" else i
        if src != "none" and key not in caps: print("no caption for item", i); continue
        for r in range(K):
            perm = [(j + r) % K for j in range(K)]; shown = [ch[p] for p in perm]; text = build_text(qs[i], shown)
            if src != "none": text = PREFIX.format(caption=caps[key]) + text
            inp = ad.to_cuda(ad.inputs_text(text))
            with torch.inference_mode(): out = ad.model(**inp, use_cache=False, return_dict=True)
            LOG.append(out.logits[0, -1, lid].float().cpu().numpy()); rows.append({"item": i, "r": r, "perm": perm, "K": K, "gold_pos": perm.index(it[i]["gold_orig"])})
        if (i + 1) % 200 == 0 or i == N - 1:
            L = np.array(LOG); g = np.array([x["gold_pos"] for x in rows]); Ks = np.array([x["K"] for x in rows]); msk = np.arange(8)[None] < Ks[:, None]
            acc = float((np.where(msk, L, -1e9).argmax(1) == g).mean()); el = time.time() - t0
            print(f"{args.target} <- {src}/{variant} [{i+1}/{N}] {el/(i+1):.2f}s/item acc(rows)={acc:.3f}", flush=True)
    np.savez(out_path, LOG=np.array(LOG, dtype=np.float32), rows=json.dumps(rows))
    print("saved", out_path, flush=True)
