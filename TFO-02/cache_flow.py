"""Part 1: information-flow cache. For each item (original option order) and condition (real audio / equal-length silence / same-domain mismatch
donor from the TFO-01 pairing) one forward with eager attention. Stores, per decoder layer: mean state over the (valid) audio span, mean state over
the text span after it, the last-token state; the LLM input embeddings averaged over the audio span (projector output); the encoder output mean;
attention mass on the audio span from the last token (per head) and averaged over text-span queries (per head); native letter logits."""
import sys, os, json, time, math, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo2 import models as M
from tfo2.common import CFG, items, pairing, table, load_audio, build_text, ROOT, LETTERS

ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", default=None)
args = ap.parse_args(); out_path = args.out or os.path.join(ROOT, "cache", f"flow_{args.tag}.pt")
t0 = time.time(); ad = M.load(args.tag, CFG, attn="eager"); model = ad.model
nL = len(ad.layers); d = ad.norm.weight.numel(); nH = ad.n_heads; lid = torch.tensor(ad.letter_ids(), device="cuda")
print(f"loaded {args.tag} in {time.time()-t0:.0f}s L={nL} d={d} H={nH}", flush=True)
it = items(); pair = pairing(args.tag); tb = table(); ctx = tb.column("context").to_pylist(); qs = tb.column("instruction").to_pylist(); chs = tb.column("choices").to_pylist()
N = len(it) if args.limit <= 0 else min(args.limit, len(it)); conds = CFG["part1_flow"]["conditions"]
tok_rate = 12.5 if CFG["models"][args.tag]["family"] == "voxtral" else None
span = {}  # set before each forward: a0, nvalid, a1
hs = {}; att_last = {}; att_txt = {}; emb = {}; enc = {}
def mk_layer(i):
    def hook(m, inp, out):
        hs[i] = (out[0] if isinstance(out, tuple) else out)[0]
    return hook
def mk_attn(i):
    def hook(m, inp, out):
        w = out[1] if isinstance(out, tuple) and len(out) > 1 else None
        if w is None: return
        w = w[0]  # (H, T, T)
        a0, nv, a1 = span["a0"], span["nvalid"], span["a1"]
        att_last[i] = w[:, -1, a0:a0 + nv].sum(-1).float()                      # (H,)
        att_txt[i] = w[:, a1 + 1:, a0:a0 + nv].sum(-1).mean(-1).float()          # (H,) mean over text-span queries
    return hook
def emb_hook(m, args_, kwargs=None):
    x = args_[0] if len(args_) else kwargs["hidden_states"]; emb["x"] = x[0]
def enc_hook(m, inp, out):
    x = out.last_hidden_state if hasattr(out, "last_hidden_state") else (out[0] if isinstance(out, tuple) else out)
    enc["x"] = x.reshape(-1, x.shape[-1]).float().mean(0)
for i, l in enumerate(ad.layers):
    l.register_forward_hook(mk_layer(i)); l.self_attn.register_forward_hook(mk_attn(i))
ad.layers[0].register_forward_pre_hook(emb_hook, with_kwargs=True); ad.audio_tower.register_forward_hook(enc_hook)
S = {c: {"AUD": torch.zeros(N, nL, d, dtype=torch.float16), "TXT": torch.zeros(N, nL, d, dtype=torch.float16), "LAST": torch.zeros(N, nL, d, dtype=torch.float16),
         "EMB": torch.zeros(N, d, dtype=torch.float16), "ENC": None, "ATT_LAST": torch.zeros(N, nL, nH, dtype=torch.float16), "ATT_TXT": torch.zeros(N, nL, nH, dtype=torch.float16),
         "LOG": torch.zeros(N, 8, dtype=torch.float32), "NTOK": torch.zeros(N, 3, dtype=torch.int32)} for c in conds}
wav_cache = {}
def wav_of(i):
    if i not in wav_cache:
        if len(wav_cache) > 32: wav_cache.clear()
        wav_cache[i] = load_audio(ctx[i]["bytes"])
    return wav_cache[i]
t1 = time.time(); fallback = False
for i in range(N):
    text = build_text(qs[i], list(chs[i])); wav = wav_of(i); donor = pair[i]["donor"]; assert pair[i]["item"] == i
    for c in conds:
        w = wav if c == "audio" else (np.zeros_like(wav) if c == "silence" else wav_of(donor))
        inputs = ad.to_cuda(ad.inputs(text, w)); ids = inputs["input_ids"][0]
        apos = torch.nonzero(ids == ad.audio_token_id).flatten(); a0, a1 = int(apos[0]), int(apos[-1]); assert a1 - a0 + 1 == apos.numel(), "audio span not contiguous"
        nvalid = a1 - a0 + 1
        if tok_rate is not None: nvalid = max(1, min(nvalid, math.ceil(len(w) / M.SR * tok_rate)))
        span.update(a0=a0, nvalid=nvalid, a1=a1); hs.clear(); att_last.clear(); att_txt.clear(); emb.clear(); enc.clear()
        with torch.inference_mode():
            out = model(**inputs, use_cache=False, return_dict=True, output_attentions=fallback)
            if len(att_last) < nL:
                if not fallback:
                    print("self_attn hooks did not expose attention weights; falling back to output_attentions=True", flush=True); fallback = True
                    out = model(**inputs, use_cache=False, return_dict=True, output_attentions=True)
                for j, w_ in enumerate(out.attentions):
                    w_ = w_[0]; att_last[j] = w_[:, -1, a0:a0 + nvalid].sum(-1).float(); att_txt[j] = w_[:, a1 + 1:, a0:a0 + nvalid].sum(-1).mean(-1).float()
            Hs = torch.stack([hs[j] for j in range(nL)]).float()  # (L, T, d)
            s = S[c]
            s["AUD"][i] = Hs[:, a0:a0 + nvalid].mean(1).half().cpu(); s["TXT"][i] = Hs[:, a1 + 1:].mean(1).half().cpu(); s["LAST"][i] = Hs[:, -1].half().cpu()
            s["EMB"][i] = emb["x"][a0:a0 + nvalid].float().mean(0).half().cpu()
            if s["ENC"] is None: s["ENC"] = torch.zeros(N, enc["x"].numel(), dtype=torch.float16)
            s["ENC"][i] = enc["x"].half().cpu()
            s["ATT_LAST"][i] = torch.stack([att_last[j] for j in range(nL)]).half().cpu(); s["ATT_TXT"][i] = torch.stack([att_txt[j] for j in range(nL)]).half().cpu()
            s["LOG"][i] = out.logits[0, -1, lid].float().cpu(); s["NTOK"][i] = torch.tensor([ids.numel(), apos.numel(), nvalid])
        del out, Hs
    if (i + 1) % 50 == 0 or i == N - 1:
        el = time.time() - t1; K = torch.tensor([m["K"] for m in it[:i + 1]]); g = torch.tensor([m["gold_orig"] for m in it[:i + 1]])
        msk = torch.arange(8)[None] < K[:, None]; acc = float((S["audio"]["LOG"][:i + 1].masked_fill(~msk, -1e9).argmax(-1) == g).float().mean())
        print(f"[{i+1}/{N}] {el/(i+1):.2f}s/item eta {el/(i+1)*(N-i-1)/60:.1f} min T={int(S['audio']['NTOK'][i,0])} audio={int(S['audio']['NTOK'][i,1])} valid={int(S['audio']['NTOK'][i,2])} att_last(audio,mean over L,H)={float(S['audio']['ATT_LAST'][i].float().mean()):.3f} acc={acc:.3f}", flush=True)
torch.save({"config": CFG, "tag": args.tag, "model": CFG["models"][args.tag]["hf"], "conds": conds, "N": N, "items": it[:N], "pairing": pair[:N], "S": S, "letters": LETTERS, "fallback_attn": fallback}, out_path)
print("saved", out_path, f"{(time.time()-t0)/60:.1f} min", flush=True)
