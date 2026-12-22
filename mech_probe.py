"""Mechanism hint on a fixed sample: how much do decoder states over the SAME audio change when the text before it changes?
Per layer: mean state over the first audio span, over the second span (if any) and at the last prompt token, under B / F / FN / RQ / FQ / L.
Also checks that the frozen audio tower output is identical across prefixes. results/mech_<tag>.json"""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo3.common import CFG, items, pairing, table, load_audio, rows_for, ROOT
from tfo3.prompts import segments_for, NeutralPicker
from tfo3.models import load

tag = sys.argv[1]; n = int(CFG["mechanism_probe"]["sample"].split()[0]); seed = CFG["seeds"]["mechanism_sample"]
CONDS_M = ["B", "F", "FN", "RQ", "FQ", "L"]
ad = load(tag); tok = ad.processor.tokenizer; lid_t = torch.tensor(ad.letter_ids(), device="cuda"); L = len(ad.layers)
it = items(); pr = pairing(tag); ctx = table().column("context").to_pylist(); picker = NeutralPicker(tok)
rng = np.random.default_rng(seed); sample = sorted(rng.choice(len(it), size=n, replace=False).tolist())
hs = {}
def mk(i):
    def hook(mod, inp, out): hs[i] = (out[0] if isinstance(out, tuple) else out)[0].detach()
    return hook
for i, l in enumerate(ad.layers): l.register_forward_hook(mk(i))
tower = {}
def tower_hook(mod, inp, out): tower["y"] = (out[0] if isinstance(out, tuple) else getattr(out, "last_hidden_state", out)).detach().float()
ad.audio_tower.register_forward_hook(tower_hook)
S = {c: {"AUD1": [], "AUD2": [], "LAST": []} for c in CONDS_M}; tower_diff = {c: [] for c in CONDS_M}; ntok = {c: [] for c in CONDS_M}
for ii in sample:
    m = it[ii]; wav = load_audio(ctx[ii]["bytes"]); sil = np.zeros_like(wav); mis = load_audio(ctx[pr[ii]["donor"]]["bytes"]); neutral = picker.pick(m["question"])[0]
    ref_tower = None
    for c in CONDS_M:
        seg = segments_for(c, m["question"], m["choices"], wav, sil, mis, neutral); inp = ad.to_cuda(ad.inputs(seg))
        with torch.inference_mode(): ad.model(**inp, use_cache=False, return_dict=True)
        ids = inp["input_ids"][0]; am = (ids == ad.audio_token_id).cpu().numpy(); pos = np.flatnonzero(am)
        # split audio positions into contiguous runs
        cuts = np.flatnonzero(np.diff(pos) > 1); runs = np.split(pos, cuts + 1)
        a1 = torch.tensor(runs[0], device="cuda"); a2 = torch.tensor(runs[1], device="cuda") if len(runs) > 1 else None
        H = torch.stack([hs[j] for j in range(L)]).float()  # (L, T, d)
        S[c]["AUD1"].append(H[:, a1].mean(1).cpu().numpy()); S[c]["LAST"].append(H[:, -1].cpu().numpy())
        S[c]["AUD2"].append(H[:, a2].mean(1).cpu().numpy() if a2 is not None else None); ntok[c].append(int(ids.numel()))
        ty = tower["y"]; ty = ty.reshape(-1, ty.shape[-1])  # (tokens over all segments, d); the first segment comes first
        if c == "B": ref_tower = ty.clone()
        ty0 = ty[:ref_tower.shape[0]] if ref_tower is not None else None  # first segment = first len(ref) rows
        tower_diff[c].append(float((ty0 - ref_tower).abs().max()) if ty0 is not None and ty0.shape == ref_tower.shape else None)
def arr(c, k): return np.stack(S[c][k])  # (n, L, d)
def cdist(A, Bm, center):
    A = A - center[None]; Bm = Bm - center[None]
    cos = (A * Bm).sum(-1) / (np.linalg.norm(A, axis=-1) * np.linalg.norm(Bm, axis=-1) + 1e-8); return 1 - cos  # (n, L)
cB1 = arr("B", "AUD1").mean(0); cBL = arr("B", "LAST").mean(0)
lo = int(np.ceil(0.5 * L)); hi = int(np.floor(0.9 * L)); W = slice(lo - 1, hi)
out = {"tag": tag, "sample_items": sample, "L": L, "window_1idx": [lo, hi], "n_tokens_mean": {c: float(np.mean(v)) for c, v in ntok.items()},
       "tower_output_max_abs_diff_vs_B": {c: (float(np.nanmax([x for x in v if x is not None])) if any(x is not None for x in v) else None) for c, v in tower_diff.items()}, "curves": {}, "window_mean": {}}
for c in CONDS_M:
    if c == "B": continue
    d1 = cdist(arr(c, "AUD1"), arr("B", "AUD1"), cB1); dL = cdist(arr(c, "LAST"), arr("B", "LAST"), cBL)
    out["curves"][f"AUD1_{c}_vs_B"] = d1.mean(0).tolist(); out["curves"][f"LAST_{c}_vs_B"] = dL.mean(0).tolist()
    out["window_mean"][f"AUD1_{c}_vs_B"] = float(d1[:, W].mean()); out["window_mean"][f"LAST_{c}_vs_B"] = float(dL[:, W].mean())
# second span of L vs its own first span, vs FQ's (question-prefixed) span, vs B's span
A2 = np.stack([x for x in S["L"]["AUD2"]]); d = cdist(A2, arr("L", "AUD1"), cB1); out["curves"]["L_AUD2_vs_L_AUD1"] = d.mean(0).tolist(); out["window_mean"]["L_AUD2_vs_L_AUD1"] = float(d[:, W].mean())
d = cdist(A2, arr("FQ", "AUD1"), cB1); out["curves"]["L_AUD2_vs_FQ_AUD1"] = d.mean(0).tolist(); out["window_mean"]["L_AUD2_vs_FQ_AUD1"] = float(d[:, W].mean())
d = cdist(A2, arr("B", "AUD1"), cB1); out["curves"]["L_AUD2_vs_B_AUD1"] = d.mean(0).tolist(); out["window_mean"]["L_AUD2_vs_B_AUD1"] = float(d[:, W].mean())
# reference scale: distance between different items' B audio states (item i vs item i+1)
A = arr("B", "AUD1"); d = cdist(A, np.roll(A, 1, axis=0), cB1); out["curves"]["B_AUD1_item_vs_other_item"] = d.mean(0).tolist(); out["window_mean"]["B_AUD1_item_vs_other_item"] = float(d[:, W].mean())
A = arr("B", "LAST"); d = cdist(A, np.roll(A, 1, axis=0), cBL); out["curves"]["B_LAST_item_vs_other_item"] = d.mean(0).tolist(); out["window_mean"]["B_LAST_item_vs_other_item"] = float(d[:, W].mean())
json.dump(out, open(os.path.join(ROOT, "results", f"mech_{tag}.json"), "w"), indent=1)
print(json.dumps({"tower": out["tower_output_max_abs_diff_vs_B"], "window_mean": {k: round(v, 4) for k, v in out["window_mean"].items()}}, indent=1))
