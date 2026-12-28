"""Part 2 stage 1: captions with real audio. --variant agnostic (one per unique clip) or aware (one per item, question shown, 'describe only')."""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo2 import models as M
from tfo2.common import CFG, items, table, load_audio, ROOT

ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--variant", required=True, choices=["agnostic", "aware"])
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--max_new_tokens", type=int, default=160); args = ap.parse_args()
out_path = os.path.join(ROOT, "results", f"captions_{args.tag}_{args.variant}.jsonl")
done = set()
if os.path.exists(out_path):
    for l in open(out_path): done.add(json.loads(l)["key"])
it = items(); tb = table(); ctx = tb.column("context").to_pylist(); qs = tb.column("instruction").to_pylist()
if args.variant == "agnostic":
    first = {}
    for i, m in enumerate(it): first.setdefault(m["audio_hash"], i)
    jobs = [(h, i) for h, i in first.items()]
else:
    jobs = [(it[i]["id"], i) for i in range(len(it))]
if args.limit: jobs = jobs[:args.limit]
jobs = [j for j in jobs if j[0] not in done]
print(f"{args.tag} {args.variant}: {len(jobs)} to do ({len(done)} done)", flush=True)
if not jobs: sys.exit(0)
ad = M.load(args.tag, CFG, attn="sdpa")
t0 = time.time(); f = open(out_path, "a")
for n, (key, i) in enumerate(jobs):
    wav = load_audio(ctx[i]["bytes"])
    prompt = CFG["part2_caption"]["stage1_agnostic"] if args.variant == "agnostic" else CFG["part2_caption"]["stage1_aware"].format(question=qs[i])
    t1 = time.time(); cap, ntok, trunc = ad.generate(ad.inputs(prompt, wav), max_new_tokens=args.max_new_tokens)
    f.write(json.dumps({"key": key, "item": i, "audio_hash": it[i]["audio_hash"], "variant": args.variant, "caption": cap, "n_tokens": ntok, "truncated": trunc, "secs": round(time.time() - t1, 2)}, ensure_ascii=False) + "\n"); f.flush()
    if (n + 1) % 50 == 0 or n == len(jobs) - 1:
        el = time.time() - t0; print(f"[{n+1}/{len(jobs)}] {el/(n+1):.2f}s/caption eta {el/(n+1)*(len(jobs)-n-1)/60:.1f} min | {cap[:80]!r}", flush=True)
print("done", out_path, flush=True)
