"""Diagnostic: is the audio encoding of a segment identical when one vs two segments are passed (native multi-audio interface)?
Compares the decoder-input audio embeddings (inputs_embeds at audio positions) per token: B (one segment) vs L (two segments)."""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo3.common import CFG, items, pairing, table, load_audio, ROOT
from tfo3.prompts import segments_for
from tfo3.models import load
tag = sys.argv[1]; attn = sys.argv[2] if len(sys.argv) > 2 else "sdpa"; fam = CFG["models"][tag]["family"]
ad = load(tag, attn=attn); it = items(); pr = pairing(tag); ctx = table().column("context").to_pylist()
emb = {}
def pre_hook(mod, args, kwargs):
    ie = kwargs.get("inputs_embeds"); emb["x"] = ie[0].detach().float() if ie is not None else None
base = ad.model.model if fam == "qwenomni" else ad.model.language_model.model
base.register_forward_pre_hook(pre_hook, with_kwargs=True)
out = {"tag": tag, "attn": attn, "items": {}}
for ii in [0, 1, 2, 3, 4]:
    m = it[ii]; wav = load_audio(ctx[ii]["bytes"]); sil = np.zeros_like(wav); mis = wav
    E = {}
    for c in ["B", "L", "RR", "B2"]:
        inp = ad.to_cuda(ad.inputs(segments_for("B" if c == "B2" else c, m["question"], m["choices"], wav, sil, mis, "N")))
        with torch.inference_mode(): ad.model(**inp, use_cache=False, return_dict=True)
        ids = inp["input_ids"][0]; pos = np.flatnonzero((ids == ad.audio_token_id).cpu().numpy()); cuts = np.flatnonzero(np.diff(pos) > 1); runs = np.split(pos, cuts + 1)
        E[c] = [emb["x"][torch.tensor(r, device="cuda")] for r in runs]
    def prof(A, Bm):
        cos = torch.nn.functional.cosine_similarity(A, Bm, dim=-1).cpu().numpy(); d = (A - Bm).norm(dim=-1).cpu().numpy() / (Bm.norm(dim=-1).cpu().numpy() + 1e-8)
        return {"rel_fro": float((A - Bm).norm() / Bm.norm()), "cos_min": float(cos.min()), "cos_mean": float(cos.mean()), "n_tok_cos_below_0.99": int((cos < 0.99).sum()), "first_bad_token": int(np.argmax(cos < 0.99)) if (cos < 0.99).any() else None, "rel_by_decile": [float(x) for x in np.array_split(d, 10).__iter__().__next__()[:0]] or [float(np.mean(ch)) for ch in np.array_split(d, 10)]}
    out["items"][ii] = {"dur": m["dur"], "n_tok": [int(x.shape[0]) for x in E["L"]], "L_seg1_vs_B": prof(E["L"][0], E["B"][0]), "L_seg2_vs_B": prof(E["L"][1], E["B"][0]), "L_seg2_vs_L_seg1": prof(E["L"][1], E["L"][0]), "RR_seg1_vs_B": prof(E["RR"][0], E["B"][0]), "RR_seg2_vs_B": prof(E["RR"][1], E["B"][0]), "B_repeat_vs_B": prof(E["B2"][0], E["B"][0])}
json.dump(out, open(os.path.join(ROOT, "results", f"diag_encoder_{tag}_{attn}.json"), "w"), indent=1)
for ii, v in out["items"].items(): print(ii, v["dur"], v["n_tok"], {k: (round(x["rel_fro"], 4), round(x["cos_min"], 3), x["n_tok_cos_below_0.99"], x["first_bad_token"]) for k, x in v.items() if isinstance(x, dict)})
print("rel by decile (L seg2 vs B), item0:", [round(x, 3) for x in out["items"][0]["L_seg2_vs_B"]["rel_by_decile"]], " seg1 vs B:", [round(x, 3) for x in out["items"][0]["L_seg1_vs_B"]["rel_by_decile"]])
