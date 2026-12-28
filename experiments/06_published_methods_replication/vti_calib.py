"""VTI-audio calibration: 50 label-free clips x m masked copies -> per-encoder-layer and projector-level steering directions. cache/vti_dirs_<tag>_p<ratio>.npz"""
import sys, os, json, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo5.common import CFG, items, table, load_audio, build_QO, load_model, ROOT
from tfo5.audio_ops import mask_segments
from tfo5.interventions import EncoderCapture, InputEmbedHook, audio_positions
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--ratio", type=float, default=0.75); ap.add_argument("--m", type=int, default=20); ap.add_argument("--n", type=int, default=50)
args = ap.parse_args(); tag = args.tag; fam = CFG["models"][tag]["family"]
ad = load_model(tag, attn="sdpa"); it = items(); ctx = table().column("context").to_pylist()
rng = np.random.default_rng(CFG["seeds"]["calib"]); clips = {}
for m in it: clips.setdefault(m["audio_hash"], m["item"])
hashes = sorted(clips); pick = rng.choice(len(hashes), size=args.n, replace=False); calib_items = [clips[hashes[k]] for k in pick]
cap = EncoderCapture(ad, "mean"); emb = InputEmbedHook(ad, fam, "capture")
def run(wav, question):
    seg = [("audio", wav), ("text", question + "\nDescribe the audio.")]; inp = ad.to_cuda(ad.inputs(seg)); emb.audio_pos = audio_positions(inp["input_ids"], ad.audio_token_id)
    with torch.inference_mode(): ad.model(**inp, use_cache=False, return_dict=True)
    enc = torch.stack([cap.out[k] for k in sorted(cap.out)]).numpy(); return enc, emb.captured.numpy()
mrng = np.random.default_rng(CFG["seeds"]["mask"]); D_enc = []; D_proj = []
for i in calib_items:
    wav = load_audio(ctx[i]["bytes"]); q = it[i]["question"]
    e0, p0 = run(wav, q); es = []; ps = []
    for k in range(args.m):
        e, p = run(mask_segments(wav, args.ratio, 100, mrng), q); es.append(e); ps.append(p)
    D_enc.append(np.mean(es, 0) - e0); D_proj.append(np.mean(ps, 0) - p0)
D_enc = np.stack(D_enc); D_proj = np.stack(D_proj)       # (n, L_enc, d_enc), (n, d_model)
def pc1(X):
    mu = X.mean(0); u, s, vt = np.linalg.svd(X, full_matrices=False); d = vt[0]
    if np.dot(d, mu) < 0: d = -d
    return d, float(s[0] ** 2 / (s ** 2).sum()), float(np.dot(d, mu) / (np.linalg.norm(mu) + 1e-9)), float(np.linalg.norm(mu))
enc_dirs = []; enc_meta = []
for l in range(D_enc.shape[1]):
    d, ev, cos_mu, nmu = pc1(D_enc[:, l]); enc_dirs.append(d * nmu); enc_meta.append({"layer": l, "explained": ev, "cos_pc1_mean": cos_mu, "mean_shift_norm": nmu})
d, ev, cos_mu, nmu = pc1(D_proj); proj_dir = d * nmu
np.savez(os.path.join(ROOT, "cache", f"vti_dirs_{tag}_p{int(args.ratio*100):03d}.npz"), enc=np.stack(enc_dirs), proj=proj_dir, calib_items=np.array(calib_items))
json.dump({"tag": tag, "ratio": args.ratio, "m": args.m, "n": args.n, "calib_items": calib_items, "enc": enc_meta, "proj": {"explained": ev, "cos_pc1_mean": cos_mu, "mean_shift_norm": nmu},
           "note": "direction = PC1 across clips of (mean over masked copies - original) of the time-mean state, scaled by the mean shift norm so alpha=1 adds one mean-shift; sign aligned with the mean shift"},
          open(os.path.join(ROOT, "results", f"vti_calib_{tag}_p{int(args.ratio*100):03d}.json"), "w"), indent=1)
print(tag, "calib done; enc explained var by layer:", [round(x["explained"], 2) for x in enc_meta][::4], "proj", round(ev, 2), "cos", round(cos_mu, 2))
