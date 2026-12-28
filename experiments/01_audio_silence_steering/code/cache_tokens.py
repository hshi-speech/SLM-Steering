"""
Information-audit cache: per-layer pooled hidden states at the AUDIO-token positions (and the text positions
after them) for the real-audio condition, so that question-free content probes can be run offline.
Stores (N, L, d) fp16 tensors: AMEAN (mean over valid audio tokens), ALAST (last valid audio token),
TMEAN (mean over positions after the audio span, i.e. question/options/assistant prefix, final position included).
"""
import argparse, json, math, time
import numpy as np, torch, pyarrow.parquet as pq
from cache_multi import FAMILIES, load_audio, build_text, SR

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--family", required=True, choices=list(FAMILIES))
    ap.add_argument("--parquet", default="/home/zixiongsu/steering/data/mmau/test_mini.parquet")
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time(); ad = FAMILIES[args.family](args.model); model = ad.model
    nL = len(ad.layers); d = ad.norm.weight.numel()
    print(f"loaded {args.model} in {time.time()-t0:.0f}s layers={nL} d={d}", flush=True)
    hs = {}
    def mk(i):
        def hook(m, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            hs[i] = h[0]  # (T, d) on GPU
        return hook
    for i, l in enumerate(ad.layers): l.register_forward_hook(mk(i))
    table = pq.read_table(args.parquet); n = table.num_rows if args.limit <= 0 else min(args.limit, table.num_rows)
    AMEAN = torch.zeros(n, nL, d, dtype=torch.float16); ALAST = torch.zeros_like(AMEAN); TMEAN = torch.zeros_like(AMEAN)
    NVALID = torch.zeros(n, 3, dtype=torch.int32); meta = []
    tok_rate = 12.5 if args.family == "voxtral" else None  # Voxtral pads every chunk to 375 tokens / 30 s
    t1 = time.time()
    for i in range(n):
        row = {k: table.column(k)[i].as_py() for k in ["context", "instruction", "choices", "answer", "other_attributes"]}
        choices = list(row["choices"]); gold = choices.index(row["answer"]) if row["answer"] in choices else -1
        oa = json.loads(row["other_attributes"]); wav = load_audio(row["context"]["bytes"]); dur = len(wav) / SR
        meta.append({"i": i, "id": oa.get("id"), "task": oa.get("task"), "sub": oa.get("sub-category"), "dataset": oa.get("dataset"),
                     "gold": gold, "n_choices": len(choices), "dur": dur, "choices": choices, "question": row["instruction"]})
        inputs = ad.inputs(build_text(row["instruction"], choices), wav)
        inputs = {k: (t.to("cuda") if torch.is_tensor(t) else t) for k, t in inputs.items()}
        with torch.inference_mode():
            model(**inputs, use_cache=False, return_dict=True)
            ids = inputs["input_ids"][0]; apos = torch.nonzero(ids == ad.audio_token_id).flatten()
            a0, a1 = int(apos[0]), int(apos[-1])  # audio span is contiguous for all three families
            nvalid = a1 - a0 + 1
            if tok_rate is not None: nvalid = max(1, min(nvalid, math.ceil(dur * tok_rate)))
            H = torch.stack([hs[j] for j in range(nL)]).float()  # (L, T, d)
            AMEAN[i] = H[:, a0:a0 + nvalid].mean(1).half().cpu(); ALAST[i] = H[:, a0 + nvalid - 1].half().cpu()
            TMEAN[i] = H[:, a1 + 1:].mean(1).half().cpu()
            NVALID[i] = torch.tensor([ids.numel(), int(apos.numel()), nvalid])
        if (i + 1) % 100 == 0 or i == n - 1:
            el = time.time() - t1; print(f"[{i+1}/{n}] {el/(i+1):.2f}s/ex eta {el/(i+1)*(n-i-1)/60:.1f}min T={int(NVALID[i,0])} audio={int(NVALID[i,1])} valid={int(NVALID[i,2])}", flush=True)
    torch.save({"meta": meta, "AMEAN": AMEAN, "ALAST": ALAST, "TMEAN": TMEAN, "NVALID": NVALID, "model": args.model, "family": args.family}, args.out)
    print("saved", args.out, f"{(time.time()-t0)/60:.1f} min", flush=True)

if __name__ == "__main__":
    main()
