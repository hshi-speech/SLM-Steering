"""
Designs A and B on Qwen2-Audio-7B-Instruct, MMAU test-mini with ROTATED option order (gold letter uniform).
A: attention amplification toward the audio span on selected heads (specialist K=20 per CV fold / random sets /
   all heads of specialist layers / all heads), pre-softmax logit bias b at all query positions after the audio span.
B: in-span token-level steering at one middle layer: h_t <- h_t + beta * (h_t - ref_t), continued forward pass.
   ref = domain-mean audio token (speech/sound/music) [opt. with dataset-identity directions projected out],
   or the same-position token of the matched silence pass.
Records option-letter logits at the final prompt position for every config.
"""
import argparse, json, math, time
import numpy as np, torch, pyarrow.parquet as pq
import transformers.models.qwen2.modeling_qwen2 as q2m
from torch import nn
from cache_multi import FAMILIES, load_audio, build_text, SR
from probes import folds_for

LETTER_IDS = list(range(32, 40))
PATCH = {"active": False, "bias": {}, "span": None, "qstart": None}
_orig_eager = q2m.eager_attention_forward

def patched_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    key_states = q2m.repeat_kv(key, module.num_key_value_groups); value_states = q2m.repeat_kv(value, module.num_key_value_groups)
    w = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None: w = w + attention_mask[:, :, :, : key_states.shape[-2]]
    if PATCH["active"] and module.layer_idx in PATCH["bias"]:
        heads, b = PATCH["bias"][module.layer_idx]; a0, a1 = PATCH["span"]; qs = PATCH["qstart"]
        w[:, heads, qs:, a0:a1 + 1] += b
    w = nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
    out = torch.matmul(w, value_states).transpose(1, 2).contiguous()
    return out, w
q2m.eager_attention_forward = patched_eager

BHOOK = {"layer": None, "fn": None, "span": None, "capture": None, "captured": {}}
def make_layer_hook(idx):
    def hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        a0, a1 = BHOOK["span"] if BHOOK["span"] else (None, None)
        if BHOOK["capture"] is not None and idx in BHOOK["capture"]:
            BHOOK["captured"][idx] = h[0, a0:a1 + 1].detach().float().clone()
        if BHOOK["layer"] == idx and BHOOK["fn"] is not None:
            h2 = h.clone(); h2[0, a0:a1 + 1] = BHOOK["fn"](h[0, a0:a1 + 1].float(), idx).to(h.dtype)
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
        return None
    return hook

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2-Audio-7B-Instruct"); ap.add_argument("--family", default="qwen2audio")
    ap.add_argument("--cache", default="cache/mmau_q2a_instruct_rot.pt", help="rotated cache: ATT + baseline logits for head selection")
    ap.add_argument("--tok", default="cache/tok_q2a_instruct.pt", help="audio-token pooled states for domain means / nuisance directions")
    ap.add_argument("--parquet", default="/home/zixiongsu/steering/data/mmau/test_mini.parquet")
    ap.add_argument("--part", default="A", choices=["A", "B"]); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--K", type=int, default=20); ap.add_argument("--rotate", type=int, default=1)
    args = ap.parse_args(); dev = "cuda"
    C = torch.load(args.cache, map_location="cpu", weights_only=False); meta_c = C["meta"]; N_all = len(meta_c)
    task = np.array([m["task"] for m in meta_c]); folds = folds_for(task, 5, seed=0); fold_of = np.zeros(N_all, dtype=int)
    for fi, (tr, te) in enumerate(folds): fold_of[te] = fi
    gold = torch.tensor([m["gold"] for m in meta_c]); ncs = torch.tensor([m["n_choices"] for m in meta_c])
    m8 = torch.arange(8)[None] < ncs[:, None]; base_corr = (C["LOG"]["audio"].masked_fill(~m8, -1e9).argmax(1) == gold).float()
    att = C["ATT"].float(); L, H = att.shape[1], att.shape[2]
    configs = []  # list of dicts: name, kind, params
    if args.part == "A":
        spec_by_fold = {}
        for fi, (tr, te) in enumerate(folds):
            a = att[tr]; c = base_corr[tr]; ac = a - a.mean(0); cc = c - c.mean()
            rho = (ac * cc[:, None, None]).mean(0) / (ac.pow(2).mean(0).sqrt() * cc.pow(2).mean().sqrt() + 1e-8)
            top = torch.topk(rho.abs().flatten(), args.K).indices; spec_by_fold[fi] = [(int(i // H), int(i % H)) for i in top]
        rng = np.random.default_rng(0); rand_sets = {s: [(int(x // H), int(x % H)) for x in rng.choice(L * H, args.K, replace=False)] for s in range(3)}
        BIAS = [0.5, 1.0, 1.5, 2.0, 3.0]
        for b in BIAS:
            configs.append({"name": f"A/spec{args.K}/b{b}", "kind": "attn", "heads": "spec", "b": b})
            for s in rand_sets: configs.append({"name": f"A/rand{args.K}_s{s}/b{b}", "kind": "attn", "heads": f"rand{s}", "b": b})
            configs.append({"name": f"A/speclayers_allheads/b{b}", "kind": "attn", "heads": "speclayers", "b": b})
            configs.append({"name": f"A/allheads/b{b}", "kind": "attn", "heads": "all", "b": b})
        def heads_for(cfg, fi):
            if cfg["heads"] == "spec": hs = spec_by_fold[fi]
            elif cfg["heads"].startswith("rand"): hs = rand_sets[int(cfg["heads"][4:])]
            elif cfg["heads"] == "speclayers": hs = [(l, h) for l in sorted({l for l, _ in spec_by_fold[fi]}) for h in range(H)]
            else: hs = [(l, h) for l in range(L) for h in range(H)]
            by = {}
            for l, h in hs: by.setdefault(l, []).append(h)
            return {l: (torch.tensor(sorted(v), device=dev), cfg["b"]) for l, v in by.items()}
        extra = {"spec_by_fold": {str(k): v for k, v in spec_by_fold.items()}, "rand_sets": {str(k): v for k, v in rand_sets.items()}}
    else:
        T = torch.load(args.tok, map_location="cpu", weights_only=False); AM = T["AMEAN"].float(); tt = np.array([m["task"] for m in T["meta"]]); ds = np.array([m["dataset"] for m in T["meta"]])
        doms = ["speech", "sound", "music"]; MU = torch.stack([AM[tt == d].mean(0) for d in doms]).to(dev)  # (3, L, d)
        LAYERS1 = [8, 12, 16, 20, 24]; BETAS = [0.1, 0.2, 0.4, 0.8]; PROJ_LAYERS1 = [12, 20]; SIL_LAYERS1 = [12, 20]
        U = {}
        for l1 in PROJ_LAYERS1:
            l = l1 - 1; cm = torch.stack([AM[ds == d, l].mean(0) for d in sorted(set(ds))]); cm = cm - cm.mean(0)
            U[l] = torch.linalg.svd(cm, full_matrices=False).Vh[:5].T.to(dev)  # (d, 5)
        for l1 in LAYERS1:
            for b in BETAS: configs.append({"name": f"B/dommean/L{l1}/beta{b}", "kind": "span", "layer": l1 - 1, "beta": b, "ref": "dommean"})
        for l1 in PROJ_LAYERS1:
            for b in BETAS: configs.append({"name": f"B/dommean_proj/L{l1}/beta{b}", "kind": "span", "layer": l1 - 1, "beta": b, "ref": "dommean_proj"})
        for l1 in SIL_LAYERS1:
            for b in BETAS: configs.append({"name": f"B/siltok/L{l1}/beta{b}", "kind": "span", "layer": l1 - 1, "beta": b, "ref": "siltok"})
        extra = {"layers": LAYERS1, "betas": BETAS}
    ad = FAMILIES[args.family](args.model); model = ad.model
    for i, l in enumerate(ad.layers): l.register_forward_hook(make_layer_hook(i))
    table = pq.read_table(args.parquet); n = N_all if args.limit <= 0 else min(args.limit, N_all)
    LOG = {c["name"]: torch.zeros(n, 8) for c in configs}; LOG["baseline"] = torch.zeros(n, 8); LOG["silence"] = torch.zeros(n, 8)
    meta = []; t0 = time.time()
    for i in range(n):
        row = {k: table.column(k)[i].as_py() for k in ["context", "instruction", "choices", "answer", "other_attributes"]}
        choices = list(row["choices"]); g = choices.index(row["answer"]) if row["answer"] in choices else -1
        if args.rotate and g >= 0:
            K = len(choices); p = i % K; choices = [choices[(j - p + g) % K] for j in range(K)]; g = p
        assert g == int(gold[i]), (i, g, int(gold[i]))
        oa = json.loads(row["other_attributes"]); wav = load_audio(row["context"]["bytes"]); text = build_text(row["instruction"], choices)
        meta.append({"i": i, "task": oa["task"], "sub": oa["sub-category"], "dataset": oa["dataset"], "gold": g, "n_choices": len(choices), "fold": int(fold_of[i])})
        inputs = ad.inputs(text, wav); inputs = {k: (t.to(dev) if torch.is_tensor(t) else t) for k, t in inputs.items()}
        ids = inputs["input_ids"][0]; apos = torch.nonzero(ids == ad.audio_token_id).flatten(); a0, a1 = int(apos[0]), int(apos[-1])
        PATCH["span"] = (a0, a1); PATCH["qstart"] = a1 + 1; BHOOK["span"] = (a0, a1)
        def run(): 
            with torch.inference_mode(): return model(**inputs, use_cache=False, return_dict=True).logits[0, -1, LETTER_IDS].float().cpu()
        PATCH["active"] = False; BHOOK["layer"] = None; BHOOK["capture"] = None
        LOG["baseline"][i] = run()
        if args.part == "B":
            sil_inputs = ad.inputs(text, np.zeros_like(wav)); sil_inputs = {k: (t.to(dev) if torch.is_tensor(t) else t) for k, t in sil_inputs.items()}
            BHOOK["capture"] = {l1 - 1 for l1 in SIL_LAYERS1}; BHOOK["captured"] = {}
            with torch.inference_mode(): LOG["silence"][i] = model(**sil_inputs, use_cache=False, return_dict=True).logits[0, -1, LETTER_IDS].float().cpu()
            sil_tok = dict(BHOOK["captured"]); BHOOK["capture"] = None
            di = doms.index(oa["task"])
        for cfg in configs:
            if cfg["kind"] == "attn":
                PATCH["bias"] = heads_for(cfg, int(fold_of[i])); PATCH["active"] = True; BHOOK["layer"] = None
                LOG[cfg["name"]][i] = run(); PATCH["active"] = False
            else:
                l = cfg["layer"]; beta = cfg["beta"]
                if cfg["ref"] == "dommean": mu = MU[di, l]; fn = lambda h, idx, mu=mu, beta=beta: h + beta * (h - mu)
                elif cfg["ref"] == "dommean_proj":
                    mu = MU[di, l]; Ul = U[l]
                    def fn(h, idx, mu=mu, beta=beta, Ul=Ul):
                        d = h - mu; d = d - (d @ Ul) @ Ul.T; return h + beta * d
                else:
                    ref = sil_tok[l]
                    def fn(h, idx, ref=ref, beta=beta):
                        T_ = min(h.shape[0], ref.shape[0]); out = h.clone(); out[:T_] = h[:T_] + beta * (h[:T_] - ref[:T_]); return out
                BHOOK["layer"] = l; BHOOK["fn"] = fn; LOG[cfg["name"]][i] = run(); BHOOK["layer"] = None; BHOOK["fn"] = None
        if (i + 1) % 25 == 0 or i == n - 1:
            el = time.time() - t0; gg = torch.tensor([m["gold"] for m in meta]); nn_ = torch.tensor([m["n_choices"] for m in meta]); mm = torch.arange(8)[None] < nn_[:, None]
            acc = lambda key: float((LOG[key][:i + 1].masked_fill(~mm, -1e9).argmax(1) == gg).float().mean())
            best = max(configs, key=lambda c: acc(c["name"]))
            print(f"[{i+1}/{n}] {el/(i+1):.2f}s/ex eta {el/(i+1)*(n-i-1)/60:.1f}min base {acc('baseline'):.3f} best {best['name']} {acc(best['name']):.3f}", flush=True)
        if (i + 1) % 200 == 0: torch.save({"meta": meta, "LOG": {k: v[:i + 1] for k, v in LOG.items()}, "configs": configs, **extra}, args.out)
    torch.save({"meta": meta, "LOG": LOG, "configs": configs, **extra}, args.out); print("saved", args.out, f"{(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
