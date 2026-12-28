"""
TFO-01 formal caches: for every MMAU test-mini item and every cyclic rotation r of its option list, run the model on
(real audio, equal-length silence, same-domain mismatched audio) with the P0 prompt and store, at the last prompt token:
the output of every decoder block (fp16), the online logit lens (native final norm + lm_head letter rows, fp32),
the native letter logits and the native top-1 token. No attention outputs (not needed here).
"""
import argparse, hashlib, json, os, sys, time
import numpy as np, torch, pyarrow.parquet as pq
sys.path.insert(0, "/home/zixiongsu/steering")
import cache_multi as cm
from tfo.pairing import build_pairing
from tfo.lens import rmsnorm

CFG = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=list(CFG["models"]))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conditions", default="audio,silence,mismatch")
    args = ap.parse_args()
    mc = CFG["models"][args.tag]; conds = args.conditions.split(",")
    cm.PROMPT_STYLE = CFG["data"]["prompt"]
    t0 = time.time(); ad = cm.FAMILIES[mc["family"]](mc["hf"]); model = ad.model
    nL = len(ad.layers); d_model = ad.norm.weight.numel()
    assert nL == mc["L"], (nL, mc["L"])
    print(f"loaded {mc['hf']} in {time.time()-t0:.0f}s: L={nL} d={d_model}", flush=True)
    tok = ad.processor.tokenizer
    letter_ids = []
    for Lt in cm.LETTERS:
        ids = tok.encode(Lt, add_special_tokens=False); assert len(ids) == 1, (Lt, ids); letter_ids.append(ids[0])
    letter_ids_t = torch.tensor(letter_ids, device="cuda")
    W = ad.lm_head.weight[letter_ids_t].detach().float(); g = ad.norm.weight.detach().float()
    eps = float(getattr(ad.norm, "variance_epsilon", getattr(ad.norm, "eps", 1e-6)))
    head = {"W": W.cpu(), "g": g.cpu(), "eps": eps, "letter_ids": letter_ids}

    resid = {}
    def mk_hook(i):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            resid[i] = h[0, -1, :].detach()
        return hook
    for i, l in enumerate(ad.layers): l.register_forward_hook(mk_hook(i))

    table = pq.read_table(CFG["data"]["parquet"])
    n_items = table.num_rows if args.limit <= 0 else min(args.limit, table.num_rows)
    cols = {k: table.column(k).to_pylist() for k in ["instruction", "choices", "answer", "other_attributes"]}
    ctx = table.column("context").to_pylist()
    meta = []
    for i in range(table.num_rows):
        oa = json.loads(cols["other_attributes"][i]); ch = list(cols["choices"][i]); b = ctx[i]["bytes"]
        wav_len = len(cm.load_audio(b)) if i < n_items else None
        meta.append({"item": i, "id": oa["id"], "audio_hash": hashlib.md5(b).hexdigest(), "task": oa["task"], "category": oa["category"],
                     "sub": oa["sub-category"], "difficulty": oa["difficulty"], "dataset": oa["dataset"], "K": len(ch),
                     "gold_orig": ch.index(cols["answer"][i]), "dur": (wav_len / cm.SR) if wav_len is not None else None})
    # durations for all items are needed for pairing; cheap to decode all once
    if n_items < table.num_rows:
        for i in range(n_items, table.num_rows): meta[i]["dur"] = len(cm.load_audio(ctx[i]["bytes"])) / cm.SR
    pairing = build_pairing(meta, seed=CFG["mismatch_pairing"]["seed"], topk=10)
    rows = [(i, r) for i in range(n_items) for r in range(meta[i]["K"])]
    R = len(rows); print(f"{n_items} items -> {R} rows x {len(conds)} conditions", flush=True)
    H = {c: torch.zeros(R, nL, d_model, dtype=torch.float16) for c in conds}
    LENS = {c: torch.zeros(R, nL, 8, dtype=torch.float32) for c in conds}
    LOG = {c: torch.zeros(R, 8, dtype=torch.float32) for c in conds}
    TOP1 = {c: torch.zeros(R, dtype=torch.long) for c in conds}
    NTOK = {c: torch.zeros(R, 2, dtype=torch.int32) for c in conds}
    row_meta = []
    wav_cache = {}
    def wav_of(i):
        if i not in wav_cache: wav_cache[i] = cm.load_audio(ctx[i]["bytes"])
        return wav_cache[i]
    t1 = time.time(); last_item = -1
    for ri, (i, r) in enumerate(rows):
        m = meta[i]; K = m["K"]; choices = list(cols["choices"][i])
        perm = [(j + r) % K for j in range(K)]                 # displayed position j shows original option perm[j]
        shown = [choices[p] for p in perm]; gold_pos = perm.index(m["gold_orig"])
        text = cm.build_text(cols["instruction"][i], shown)
        wav = wav_of(i); donor = pairing[i]["donor"]
        row_meta.append({"row": ri, "item": i, "r": r, "perm": perm, "gold_pos": gold_pos, "K": K, "donor": donor})
        for c in conds:
            if c == "audio": w = wav
            elif c == "silence": w = np.zeros_like(wav)
            elif c == "mismatch": w = wav_of(donor)
            else: raise ValueError(c)
            inputs = ad.inputs(text, w); inputs = {k: (t.to("cuda") if torch.is_tensor(t) else t) for k, t in inputs.items()}
            with torch.inference_mode():
                out = model(**inputs, use_cache=False, return_dict=True)
                hs = torch.stack([resid[j] for j in range(nL)]).float()          # (L, d) fp32 from the bf16 stream
                LENS[c][ri] = (rmsnorm(hs, g, eps) @ W.T).cpu()
                H[c][ri] = hs.to(torch.float16).cpu()
                LOG[c][ri] = out.logits[0, -1, letter_ids_t].float().cpu()
                TOP1[c][ri] = int(out.logits[0, -1].argmax())
                ids = inputs["input_ids"][0]; NTOK[c][ri, 0] = ids.numel(); NTOK[c][ri, 1] = int((ids == ad.audio_token_id).sum())
            del out
        if i != last_item and len(wav_cache) > 64: wav_cache.clear()
        last_item = i
        if (ri + 1) % 100 == 0 or ri == R - 1:
            el = time.time() - t1
            g_ = torch.tensor([rm["gold_pos"] for rm in row_meta]); Ks = torch.tensor([rm["K"] for rm in row_meta])
            msk = torch.arange(8)[None] < Ks[:, None]
            acc = float((LOG["audio"][:ri + 1].masked_fill(~msk, -1e9).argmax(-1) == g_).float().mean())
            print(f"[{ri+1}/{R}] {el/(ri+1):.2f}s/row eta {el/(ri+1)*(R-ri-1)/60:.1f} min running acc(audio)={acc:.3f}", flush=True)
    torch.save({"config": CFG, "tag": args.tag, "model": mc["hf"], "family": mc["family"], "prompt": cm.PROMPT_STYLE, "conds": conds,
                "meta": meta[:n_items], "pairing": pairing[:n_items], "rows": row_meta, "H": H, "LENS": LENS, "LOG": LOG, "TOP1": TOP1, "NTOK": NTOK,
                "head": head, "letters": cm.LETTERS}, args.out)
    print("saved", args.out, f"total {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
