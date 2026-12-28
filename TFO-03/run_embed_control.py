"""Numeric control B_dup: the B prompt (one audio segment) answered from the audio embeddings that the encoder produces when the
SAME clip is passed twice (the two-segment batch used by L / RR / LN / LS / LM / XNSQO). The decoder input is captured by a pre-hook
during a native two-segment forward (first segment), spliced into the B prompt's embeddings, and the LM is run on inputs_embeds.
Validation (first --check rows): running the LM on B's own captured embeddings reproduces B's native letter logits.
cache/cond_<tag>_B_dup.npz (same format as other conditions), results/embed_check_<tag>.json"""
import sys, os, json, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo3.common import CFG, items, pairing, table, load_audio, rows_for, masked_argmax, ROOT, code_version
from tfo3.prompts import segments_for, NeutralPicker
from tfo3.models import load
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--check", type=int, default=40); ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args(); tag = args.tag; fam = CFG["models"][tag]["family"]
ad = load(tag); tok = ad.processor.tokenizer; lid_t = torch.tensor(ad.letter_ids(), device="cuda"); lset = set(ad.letter_ids())
it = items(); pr = pairing(tag); ctx = table().column("context").to_pylist(); rows = rows_for(); picker = NeutralPicker(tok)
if args.limit: rows = [r for r in rows if r["item"] < args.limit]
R = len(rows)
emb = {}
def pre_hook(mod, a, kw):
    ie = kw.get("inputs_embeds"); emb["x"] = ie[0].detach() if ie is not None else None
base = ad.model.model if fam == "qwenomni" else ad.model.language_model.model
base.register_forward_pre_hook(pre_hook, with_kwargs=True)
def audio_runs(ids):
    pos = np.flatnonzero((ids == ad.audio_token_id).cpu().numpy()); cuts = np.flatnonzero(np.diff(pos) > 1); return np.split(pos, cuts + 1)
@torch.inference_mode()
def forward_embeds(E):
    T = E.shape[0]; am = torch.ones(1, T, dtype=torch.long, device="cuda"); kw = {}
    if fam == "qwenomni": kw["position_ids"] = torch.arange(T, device="cuda").view(1, 1, T).expand(3, 1, T).contiguous()
    torch.cuda.synchronize(); t0 = time.time()
    out = ad.model(inputs_embeds=E[None], attention_mask=am, use_cache=False, return_dict=True, **kw)
    torch.cuda.synchronize(); lg = out.logits[0, -1]; return lg[lid_t].float().cpu().numpy(), int(lg.argmax()), time.time() - t0
wavs = {}
def wav_of(i):
    if i not in wavs: wavs[i] = load_audio(ctx[i]["bytes"])
    return wavs[i]
zB = np.load(os.path.join(ROOT, "cache", f"cond_{tag}_B.npz"))["LOG"] if os.path.exists(os.path.join(ROOT, "cache", f"cond_{tag}_B.npz")) else None
LOG = np.zeros((R, 8), np.float32); TOP1 = np.zeros(R, np.int64); NTOK = np.zeros((R, 2), np.int32); SEC = np.zeros(R, np.float32)
chk = {"path_reproduces_native_B_max_abs_logit_diff": [], "path_argmax_agree": [], "dup_vs_single_rel_fro": [], "dup_vs_single_min_cos": [], "dup_argmax_agree_with_B": []}
torch.cuda.reset_peak_memory_stats(); t1 = time.time()
for ri, rw in enumerate(rows):
    m = it[rw["item"]]; shown = [m["choices"][p] for p in rw["perm"]]; wav = wav_of(rw["item"]); sil = np.zeros_like(wav); mis = wav_of(pr[rw["item"]]["donor"]); neutral = picker.pick(m["question"])[0]
    inpL = ad.to_cuda(ad.inputs(segments_for("L", m["question"], shown, wav, sil, mis, neutral)))
    with torch.inference_mode(): ad.model(**inpL, use_cache=False, return_dict=True)
    runs = audio_runs(inpL["input_ids"][0]); E2 = emb["x"][torch.tensor(runs[0], device="cuda")].clone()
    inpB = ad.to_cuda(ad.inputs(segments_for("B", m["question"], shown, wav, sil, mis, neutral))); idsB = inpB["input_ids"][0]; posB = torch.tensor(audio_runs(idsB)[0], device="cuda")
    assert posB.numel() == E2.shape[0], (posB.numel(), E2.shape)
    with torch.inference_mode(): EB_text = ad.model.get_input_embeddings()(idsB[None])[0].clone()
    E = EB_text.clone(); E[posB] = E2.to(E.dtype)
    lg, top1, dt = forward_embeds(E); LOG[ri] = lg; TOP1[ri] = top1; NTOK[ri] = (idsB.numel(), posB.numel()); SEC[ri] = dt
    if ri < args.check:
        with torch.inference_mode(): outB = ad.model(**inpB, use_cache=False, return_dict=True); lgB = outB.logits[0, -1, lid_t].float().cpu().numpy()
        EB = emb["x"].clone(); lgP, _, _ = forward_embeds(EB)
        chk["path_reproduces_native_B_max_abs_logit_diff"].append(float(np.abs(lgP[:rw["K"]] - lgB[:rw["K"]]).max())); chk["path_argmax_agree"].append(bool(masked_argmax(lgP, rw["K"]) == masked_argmax(lgB, rw["K"])))
        e1 = EB[posB].float(); e2 = E2.float(); chk["dup_vs_single_rel_fro"].append(float((e2 - e1).norm() / e1.norm())); chk["dup_vs_single_min_cos"].append(float(torch.nn.functional.cosine_similarity(e2, e1, dim=-1).min()))
        chk["dup_argmax_agree_with_B"].append(bool(masked_argmax(lg, rw["K"]) == masked_argmax(lgB, rw["K"])))
    if (ri + 1) % 500 == 0 or ri == R - 1:
        el = time.time() - t1; print(f"[B_dup] {ri+1}/{R} {el/(ri+1):.3f}s/row eta {el/(ri+1)*(R-ri-1)/60:.1f} min", flush=True)
peak = torch.cuda.max_memory_allocated() / 1e9
suffix = f"_lim{args.limit}" if args.limit else ""
np.savez(os.path.join(ROOT, "cache", f"cond_{tag}_B_dup{suffix}.npz"), LOG=LOG, TOP1=TOP1, NTOK=NTOK, SEC=SEC, rows_item=np.array([r["item"] for r in rows]), rows_r=np.array([r["r"] for r in rows]))
summary = {"tag": tag, "rows": R, "check_rows": args.check, "path_reproduces_native_B": {"max_abs_logit_diff": max(chk["path_reproduces_native_B_max_abs_logit_diff"]), "argmax_agree_rate": float(np.mean(chk["path_argmax_agree"]))},
           "dup_vs_single_embeddings": {"rel_fro_mean": float(np.mean(chk["dup_vs_single_rel_fro"])), "rel_fro_max": float(np.max(chk["dup_vs_single_rel_fro"])), "min_cos": float(np.min(chk["dup_vs_single_min_cos"]))},
           "B_dup_argmax_agree_with_B_check_rows": float(np.mean(chk["dup_argmax_agree_with_B"])), "peak_mem_GB": peak, "mean_forward_sec": float(SEC.mean()), "code_version": code_version()}
if zB is not None and not args.limit:
    K = np.array([r["K"] for r in rows]); agree = np.mean([masked_argmax(LOG[i], K[i]) == masked_argmax(zB[i], K[i]) for i in range(R)]); summary["B_dup_argmax_agree_with_B_all_rows"] = float(agree)
json.dump(summary, open(os.path.join(ROOT, "results", f"embed_check_{tag}{suffix}.json"), "w"), indent=1)
MAN = os.path.join(ROOT, "results", "manifest.json"); man = json.load(open(MAN)) if os.path.exists(MAN) else {}
man[f"{tag}/B_dup{suffix}"] = {"status": "done", "rows": R, "mean_forward_sec": float(SEC.mean()), "wall_min": (time.time() - t1) / 60, "peak_mem_GB": peak, "mean_tokens": float(NTOK[:, 0].mean()), "mean_audio_tokens": float(NTOK[:, 1].mean()),
                              "first_token_letter_rate": float(np.isin(TOP1, list(lset)).mean()), "code_version": code_version(), "attn": "sdpa", "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "note": "embedding-insertion control (not a native prompt)"}
json.dump(man, open(MAN, "w"), indent=1, ensure_ascii=False)
print(json.dumps(summary, indent=1))
