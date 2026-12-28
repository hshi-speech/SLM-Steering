"""Mechanism hint on a fixed sample: how much do decoder states over the SAME audio change when the text before it changes?
Per layer: mean state over the first audio span, over the second span (if any) and at the last prompt token, under B / F / FN / RQ / FQ / L.
Also checks what the decoder receives from the frozen audio tower (+ projector) at the audio positions: it must not depend on the prefix
(and the second segment of L must equal the first). results/mech_<tag>.json"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo3.common import CFG, items, pairing, table, load_audio, ROOT
from tfo3.prompts import segments_for, NeutralPicker
from tfo3.models import load

tag = sys.argv[1]; n = int(CFG["mechanism_probe"]["sample"].split()[0]); seed = CFG["seeds"]["mechanism_sample"]; fam = CFG["models"][tag]["family"]
CONDS_M = ["B", "F", "FN", "RQ", "FQ", "L"]
ad = load(tag); tok = ad.processor.tokenizer; L = len(ad.layers)
it = items(); pr = pairing(tag); ctx = table().column("context").to_pylist(); picker = NeutralPicker(tok)
rng = np.random.default_rng(seed); sample = sorted(rng.choice(len(it), size=n, replace=False).tolist())
hs = {}
def mk(i):
    def hook(mod, inp, out): hs[i] = (out[0] if isinstance(out, tuple) else out)[0].detach()
    return hook
for i, l in enumerate(ad.layers): l.register_forward_hook(mk(i))
emb = {}
def pre_hook(mod, args, kwargs):
    ie = kwargs.get("inputs_embeds")
    if ie is None and args and torch.is_tensor(args[0]) and args[0].dtype.is_floating_point: ie = args[0]
    emb["x"] = ie[0].detach().float() if ie is not None else None
base = ad.model.model if fam == "qwenomni" else ad.model.language_model.model
base.register_forward_pre_hook(pre_hook, with_kwargs=True)
S = {c: {"AUD1": [], "AUD2": [], "LAST": []} for c in CONDS_M}; ntok = {c: [] for c in CONDS_M}
E = {c: {"max_abs": [], "rel_fro": [], "min_cos": []} for c in CONDS_M}; E2 = {"max_abs": [], "rel_fro": [], "min_cos": []}; scale = []
def cmp(A, Bm):
    d = (A - Bm); cos = torch.nn.functional.cosine_similarity(A, Bm, dim=-1)
    return float(d.abs().max()), float(d.norm() / (Bm.norm() + 1e-8)), float(cos.min())
for ii in sample:
    m = it[ii]; wav = load_audio(ctx[ii]["bytes"]); sil = np.zeros_like(wav); mis = load_audio(ctx[pr[ii]["donor"]]["bytes"]); neutral = picker.pick(m["question"])[0]
    refE = None
    for c in CONDS_M:
        seg = segments_for(c, m["question"], m["choices"], wav, sil, mis, neutral); inp = ad.to_cuda(ad.inputs(seg))
        with torch.inference_mode(): ad.model(**inp, use_cache=False, return_dict=True)
        ids = inp["input_ids"][0]; am = (ids == ad.audio_token_id).cpu().numpy(); pos = np.flatnonzero(am)
        cuts = np.flatnonzero(np.diff(pos) > 1); runs = np.split(pos, cuts + 1)
        a1 = torch.tensor(runs[0], device="cuda"); a2 = torch.tensor(runs[1], device="cuda") if len(runs) > 1 else None
        H = torch.stack([hs[j] for j in range(L)]).float()  # (L, T, d)
        S[c]["AUD1"].append(H[:, a1].mean(1).cpu().numpy()); S[c]["LAST"].append(H[:, -1].cpu().numpy())
        S[c]["AUD2"].append(H[:, a2].mean(1).cpu().numpy() if a2 is not None else None); ntok[c].append(int(ids.numel()))
        if emb.get("x") is not None:
            e1 = emb["x"][a1]
            if c == "B": refE = e1.clone(); scale.append(float(refE.abs().max()))
            if refE is not None and e1.shape == refE.shape:
                mx, rf, mc = cmp(e1, refE); E[c]["max_abs"].append(mx); E[c]["rel_fro"].append(rf); E[c]["min_cos"].append(mc)
            if a2 is not None:
                mx, rf, mc = cmp(emb["x"][a2], e1); E2["max_abs"].append(mx); E2["rel_fro"].append(rf); E2["min_cos"].append(mc)
def arr(c, k): return np.stack(S[c][k])
def cdist(A, Bm, center):
    A = A - center[None]; Bm = Bm - center[None]
    cos = (A * Bm).sum(-1) / (np.linalg.norm(A, axis=-1) * np.linalg.norm(Bm, axis=-1) + 1e-8); return 1 - cos
cB1 = arr("B", "AUD1").mean(0); cBL = arr("B", "LAST").mean(0)
lo = int(np.ceil(0.5 * L)); hi = int(np.floor(0.9 * L)); W = slice(lo - 1, hi)
def agg(d): return {k: (float(np.max(v)) if k != "min_cos" else float(np.min(v))) if v else None for k, v in d.items()}
out = {"tag": tag, "sample_items": sample, "L": L, "window_1idx": [lo, hi], "n_tokens_mean": {c: float(np.mean(v)) for c, v in ntok.items()},
       "decoder_input_at_first_audio_span_vs_B": {c: agg(E[c]) for c in CONDS_M if c != "B"}, "decoder_input_second_span_vs_first_span_L": agg(E2),
       "decoder_input_abs_scale_max": float(np.max(scale)) if scale else None,
       "note": "decoder_input = inputs_embeds at the audio positions = frozen tower + projector output; max_abs over items of the max |Δ|, rel_fro = max over items of ||Δ||_F/||ref||_F, min_cos = min per-token cosine",
       "curves": {}, "window_mean": {}}
for c in CONDS_M:
    if c == "B": continue
    d1 = cdist(arr(c, "AUD1"), arr("B", "AUD1"), cB1); dL = cdist(arr(c, "LAST"), arr("B", "LAST"), cBL)
    out["curves"][f"AUD1_{c}_vs_B"] = d1.mean(0).tolist(); out["curves"][f"LAST_{c}_vs_B"] = dL.mean(0).tolist()
    out["window_mean"][f"AUD1_{c}_vs_B"] = float(d1[:, W].mean()); out["window_mean"][f"LAST_{c}_vs_B"] = float(dL[:, W].mean())
A2 = np.stack([x for x in S["L"]["AUD2"]])
for name, ref in [("L_AUD2_vs_L_AUD1", arr("L", "AUD1")), ("L_AUD2_vs_FQ_AUD1", arr("FQ", "AUD1")), ("L_AUD2_vs_B_AUD1", arr("B", "AUD1"))]:
    d = cdist(A2, ref, cB1); out["curves"][name] = d.mean(0).tolist(); out["window_mean"][name] = float(d[:, W].mean())
A = arr("B", "AUD1"); d = cdist(A, np.roll(A, 1, axis=0), cB1); out["curves"]["B_AUD1_item_vs_other_item"] = d.mean(0).tolist(); out["window_mean"]["B_AUD1_item_vs_other_item"] = float(d[:, W].mean())
A = arr("B", "LAST"); d = cdist(A, np.roll(A, 1, axis=0), cBL); out["curves"]["B_LAST_item_vs_other_item"] = d.mean(0).tolist(); out["window_mean"]["B_LAST_item_vs_other_item"] = float(d[:, W].mean())
json.dump(out, open(os.path.join(ROOT, "results", f"mech_{tag}.json"), "w"), indent=1)
print(json.dumps({"decoder_input_vs_B": out["decoder_input_at_first_audio_span_vs_B"], "second_vs_first": out["decoder_input_second_span_vs_first_span_L"], "scale": out["decoder_input_abs_scale_max"], "window_mean": {k: round(v, 4) for k, v in out["window_mean"].items()}}, indent=1))
