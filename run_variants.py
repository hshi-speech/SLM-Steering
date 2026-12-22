"""TFO-05 variant runner: one model, one or more variants, all 3,974 rows (resume-able). cache/var_<tag>_<variant>.npz"""
import sys, os, json, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo5.common import CFG, items, pairing, table, load_audio, rows_for, masked_argmax, build_QO, LETTERS, load_model, ROOT, window_layers, mata_layers, valid_audio_tokens
from tfo5.audio_ops import blur, crop
from tfo5.interventions import MATA, install_mata, EncoderAdd, EncoderCapture, EncoderNeutralize, InputEmbedHook, audio_positions, attention_stats

INSTR = {"P0": "Answer with the option's letter from the given choices directly.",
         "elim": "Compare each option with the audio evidence and eliminate the options that are not supported by what you hear. Answer with the option's letter from the given choices directly.",
         "acoustic": "Focus on acoustic cues such as timbre, rhythm, pitch, intensity, repetition and source identity. Answer with the option's letter from the given choices directly.",
         "counterfactual": "For each option, consider what you would need to hear for it to be true, and check whether you actually heard it. Answer with the option's letter from the given choices directly.",
         "P3": "Respond with only the letter of the correct option."}
MAIN_MATA = {"alpha": 0.1, "layers": "prop"}
VARIANTS = {
    "B_eager": {"seg": "B", "attn": "eager", "capture": True}, "G_eager": {"seg": "G", "attn": "eager", "capture": True, "r0_only": True},
    "mata_main": {"seg": "B", "attn": "mata", "mata": MAIN_MATA}, "mata_a005": {"seg": "B", "attn": "mata", "mata": {"alpha": 0.05, "layers": "prop"}}, "mata_a02": {"seg": "B", "attn": "mata", "mata": {"alpha": 0.2, "layers": "prop"}},
    "mata_lit": {"seg": "B", "attn": "mata", "mata": {"alpha": 0.1, "layers": "lit"}}, "mata_sil": {"seg": "B", "attn": "mata", "mata": MAIN_MATA, "wav": "silence"},
    "blur_S": {"seg": "B", "wav": "blur_S"}, "blur_8": {"seg": "B", "wav": "blur", "W": 8}, "blur_30": {"seg": "B", "wav": "blur", "W": 30},
    "vti_enc_a05_p075": {"seg": "B", "vti": {"site": "enc", "alpha": 0.5, "p": 0.75}}, "vti_enc_a02_p075": {"seg": "B", "vti": {"site": "enc", "alpha": 0.2, "p": 0.75}}, "vti_enc_a10_p075": {"seg": "B", "vti": {"site": "enc", "alpha": 1.0, "p": 0.75}},
    "vti_enc_a05_p050": {"seg": "B", "vti": {"site": "enc", "alpha": 0.5, "p": 0.5}}, "vti_proj_a05_p075": {"seg": "B", "vti": {"site": "proj", "alpha": 0.5, "p": 0.75}}, "vti_proj_a02_p075": {"seg": "B", "vti": {"site": "proj", "alpha": 0.2, "p": 0.75}},
    "crop_C_rel": {"seg": "C", "crop": "rel"}, "crop_XC_rel": {"seg": "XC", "crop": "rel"}, "crop_C_rand": {"seg": "C", "crop": "rand"},
    "sink_neutralize": {"seg": "B", "sink": True},
    # post-hoc additions (2026-12-22, after the Omni-3B results; see config.json "posthoc_additions")
    "sink_enc_last": {"seg": "B", "sink_enc": "last", "posthoc": True}, "sink_enc_all": {"seg": "B", "sink_enc": "all", "posthoc": True},
    "vti_enc_a01_p075": {"seg": "B", "vti": {"site": "enc", "alpha": 0.1, "p": 0.75}, "posthoc": True},
    "prompt_elim": {"seg": "B", "prompt": "elim"}, "prompt_acoustic": {"seg": "B", "prompt": "acoustic"}, "prompt_counterfactual": {"seg": "B", "prompt": "counterfactual"}, "prompt_P3": {"seg": "B", "prompt": "P3"},
}
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--variants", required=True); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--ckpt", type=int, default=500)
args = ap.parse_args(); tag = args.tag; fam = CFG["models"][tag]["family"]; variants = [v for v in args.variants.split(",") if v]; assert all(v in VARIANTS for v in variants), variants
need_attn = {VARIANTS[v].get("attn", "sdpa") for v in variants}; assert len(need_attn) == 1, "one attention implementation per launch"; attn_impl = need_attn.pop()
t0 = time.time(); ad = load_model(tag, attn=("eager" if attn_impl in ("eager", "mata") else "sdpa")); tok = ad.processor.tokenizer; lid = ad.letter_ids(); lid_t = torch.tensor(lid, device="cuda")
if attn_impl == "mata": install_mata(ad, fam)
it = items(); pr = pairing(tag); ctx = table().column("context").to_pylist(); rows_all = rows_for(); L = len(ad.layers); W_LAY = window_layers(L)
prep_p = os.path.join(ROOT, "results", f"prep_{tag}.json"); PREP = json.load(open(prep_p)) if os.path.exists(prep_p) else None
MAN = os.path.join(ROOT, "results", "manifest.json")
def manifest_update(key, rec):
    m = json.load(open(MAN)) if os.path.exists(MAN) else {}; m[key] = rec; json.dump(m, open(MAN, "w"), indent=1, ensure_ascii=False)
wavs = {}
def wav_of(i):
    if i not in wavs: wavs[i] = load_audio(ctx[i]["bytes"])
    return wavs[i]
print(f"loaded {tag} ({attn_impl}) in {time.time()-t0:.0f}s; variants {variants}", flush=True)
for vname in variants:
    V = VARIANTS[vname]; rows = [r for r in rows_all if (r["r"] == 0 if V.get("r0_only") else True)]
    if args.limit: rows = [r for r in rows if r["item"] < args.limit]
    R = len(rows); suffix = f"_lim{args.limit}" if args.limit else ""
    final = os.path.join(ROOT, "cache", f"var_{tag}_{vname}{suffix}.npz"); part = os.path.join(ROOT, "cache", f"partial_{tag}_{vname}{suffix}.npz")
    if os.path.exists(final): print(f"[{vname}] exists, skip", flush=True); continue
    if V.get("wav") == "blur_S" or "crop" in V:
        assert PREP is not None, "run prepare.py first (needs B_eager / G_eager)"
    # per-variant hooks
    hooks = []; emb_hook = None
    if "vti" in V:
        d = np.load(os.path.join(ROOT, "cache", f"vti_dirs_{tag}_p{int(V['vti']['p']*100):03d}.npz"))
        if V["vti"]["site"] == "enc": hooks.append(EncoderAdd(ad, d["enc"], V["vti"]["alpha"]))
        else: emb_hook = InputEmbedHook(ad, fam, "add", direction=d["proj"], alpha=V["vti"]["alpha"])
    if V.get("sink"): emb_hook = InputEmbedHook(ad, fam, "sink_neutralize")
    enc_neut = None
    if V.get("sink_enc"): enc_neut = EncoderNeutralize(ad, V["sink_enc"]); hooks.append(enc_neut)
    if "mata" in V:
        MATA.enabled = True; MATA.alpha = V["mata"]["alpha"]; MATA.layers = set(mata_layers(L, literal=(V["mata"]["layers"] == "lit")))
    else: MATA.enabled = False
    enc_cap = EncoderCapture(ad, "stats") if V.get("capture") else None
    LOG = np.zeros((R, 8), np.float32); TOP1 = np.zeros(R, np.int64); NTOK = np.zeros((R, 2), np.int32); SEC = np.zeros(R, np.float32)
    TOPK_ID = np.zeros((R, 16), np.int64); TOPK_LG = np.zeros((R, 16), np.float32); RL = np.zeros((R, L), np.float32); SAL = np.empty(R, dtype=object); ENC = np.empty(R, dtype=object); SINK = np.empty(R, dtype=object)
    start = 0
    if os.path.exists(part):
        z = np.load(part, allow_pickle=True); start = int(z["done"])
        for name, arr in [("LOG", LOG), ("TOP1", TOP1), ("NTOK", NTOK), ("SEC", SEC), ("TOPK_ID", TOPK_ID), ("TOPK_LG", TOPK_LG), ("RL", RL)]: arr[:start] = z[name][:start]
        for name, arr in [("SAL", SAL), ("ENC", ENC), ("SINK", SINK)]: arr[:start] = z[name][:start]
        print(f"[{vname}] resuming at {start}", flush=True)
    torch.cuda.reset_peak_memory_stats(); t1 = time.time(); first_text = None
    for ri in range(start, R):
        rw = rows[ri]; m = it[rw["item"]]; shown = [m["choices"][p] for p in rw["perm"]]; Q, O = build_QO(m["question"], shown)
        if "prompt" in V: O = O.replace(INSTR["P0"], INSTR[V["prompt"]])
        wav = wav_of(rw["item"]); dur = len(wav) / 16000
        if V.get("wav") == "silence": wav_in = np.zeros_like(wav)
        elif V.get("wav") == "blur": wav_in = blur(wav, V["W"])
        elif V.get("wav") == "blur_S": wav_in = blur(wav, PREP[str(rw["item"])]["W_ms"])
        else: wav_in = wav
        if V["seg"] == "B": seg = [("audio", wav_in), ("text", Q), ("text", O)]
        elif V["seg"] == "G": seg = [("audio", wav_in), ("text", "Describe the audio.")]
        elif V["seg"] in ("C", "XC"):
            win = PREP[str(rw["item"])]["crop_rel" if V["crop"] == "rel" else "crop_rand"]; cw = crop(wav, win[0], win[1])
            seg = [("audio", cw), ("text", Q), ("text", O)] if V["seg"] == "C" else [("audio", wav), ("text", Q), ("audio", cw), ("text", Q), ("text", O)]
        inp = ad.inputs(seg); inp = ad.to_cuda(inp); ids = inp["input_ids"]; apos = audio_positions(ids, ad.audio_token_id)
        if "mata" in V: MATA.audio_pos = apos
        if emb_hook is not None: emb_hook.audio_pos = apos
        if enc_neut is not None: enc_neut.begin()
        torch.cuda.synchronize(); ts = time.time()
        with torch.inference_mode(): out = ad.model(**inp, use_cache=False, return_dict=True, output_attentions=bool(V.get("capture")))
        torch.cuda.synchronize(); SEC[ri] = time.time() - ts
        if enc_neut is not None: SINK[ri] = enc_neut.finish()
        lg = out.logits[0, -1].float(); LOG[ri] = lg[lid_t].cpu().numpy(); TOP1[ri] = int(lg.argmax()); NTOK[ri] = (ids.numel(), int(apos.numel()))
        tv, ti = torch.topk(lg, 16); TOPK_ID[ri] = ti.cpu().numpy(); TOPK_LG[ri] = tv.cpu().numpy()
        if V.get("capture"):
            rl, r4, sal = attention_stats(out.attentions, apos, W_LAY); RL[ri] = rl; nval = min(valid_audio_tokens(fam, dur), len(sal)); SAL[ri] = sal[:nval].astype(np.float32)
            ENC[ri] = [enc_cap.out[k] for k in sorted(enc_cap.out)]
        if V.get("sink"): SINK[ri] = emb_hook.stats
        if first_text is None: first_text = tok.decode([int(x) for x in ids[0].tolist() if x != ad.audio_token_id])
        del out
        if (ri + 1) % args.ckpt == 0 or ri == R - 1:
            np.savez(part, LOG=LOG, TOP1=TOP1, NTOK=NTOK, SEC=SEC, TOPK_ID=TOPK_ID, TOPK_LG=TOPK_LG, RL=RL, SAL=SAL, ENC=ENC, SINK=SINK, done=ri + 1)
            el = time.time() - t1; print(f"[{vname}] {ri+1}/{R} {el/(ri+1-start):.3f}s/row eta {el/(ri+1-start)*(R-ri-1)/60:.1f} min", flush=True)
    peak = torch.cuda.max_memory_allocated() / 1e9
    np.savez(final, LOG=LOG, TOP1=TOP1, NTOK=NTOK, SEC=SEC, TOPK_ID=TOPK_ID, TOPK_LG=TOPK_LG, RL=RL, SAL=SAL, ENC=ENC, SINK=SINK, rows_item=np.array([r["item"] for r in rows]), rows_r=np.array([r["r"] for r in rows]))
    if os.path.exists(part): os.remove(part)
    for h in hooks: h.remove()
    if emb_hook is not None: emb_hook.remove()
    if enc_cap is not None: enc_cap.remove()
    MATA.enabled = False
    manifest_update(f"{tag}/{vname}{suffix}", {"rows": R, "attn": attn_impl, "mean_forward_sec": float(SEC.mean()), "wall_min": (time.time() - t1) / 60, "peak_mem_GB": peak, "mean_tokens": float(NTOK[:, 0].mean()), "mean_audio_tokens": float(NTOK[:, 1].mean()),
                                              "first_token_letter_rate": float(np.isin(TOP1, lid).mean()), "spec": {k: v for k, v in V.items()}, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "example_text_row0": first_text})
    print(f"[{vname}] saved ({R} rows, {SEC.mean()*1000:.0f} ms/row, letter-rate {np.isin(TOP1, lid).mean():.3f})", flush=True)
print("all done", flush=True)
