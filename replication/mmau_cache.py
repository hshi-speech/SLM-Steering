"""
Run Qwen2.5-Omni-7B (Thinker only) over MMAU test-mini under several audio
conditions and cache, at the final prompt position:
  * residual-stream state after every decoder layer   (N, L, d)   fp16
  * next-token logits for option letters A..H          (N, 8)     fp32
  * per-head attention mass on audio tokens (audio cond only) (N, L, H) fp16
All steering variants are then computed offline from this cache.
"""
import argparse, io, json, os, re, time
import numpy as np
import torch
import soundfile as sf
import librosa
import pyarrow.parquet as pq
from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor

MODEL = "Qwen/Qwen2.5-Omni-7B"
AUDIO_TOKEN_ID = 151646
LETTERS = "ABCDEFGH"
SR = 16000


def load_audio(b: bytes) -> np.ndarray:
    data, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    if sr != SR:
        data = librosa.resample(data, orig_sr=sr, target_sr=SR)
    return data.astype(np.float32)


def make_variant(wav: np.ndarray, cond: str, rng: np.random.Generator) -> np.ndarray:
    if cond == "audio":
        return wav
    if cond == "silence":
        return np.zeros_like(wav)
    if cond == "noise":  # white noise at -40 dBFS, matched duration
        return (rng.standard_normal(len(wav)) * 0.01).astype(np.float32)
    if cond == "reverse":  # time reversal: keeps spectral stats, destroys order
        return wav[::-1].copy()
    if cond == "shuffle":  # shuffle 1 s segments
        seg = SR
        n = len(wav) // seg
        parts = [wav[i * seg:(i + 1) * seg] for i in range(n)]
        tail = wav[n * seg:]
        rng.shuffle(parts)
        return np.concatenate(parts + [tail]).astype(np.float32)
    raise ValueError(cond)


_prefix = re.compile(r"^\(([A-Ha-h])\)\s*")


def build_text(question: str, choices: list[str]) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {_prefix.sub('', c).strip()}" for i, c in enumerate(choices))
    return (f"{question}\nPlease choose the answer from the following options:\n{opts}\n"
            f"Answer with the option's letter from the given choices directly.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="/home/zixiongsu/steering/data/mmau/test_mini.parquet")
    ap.add_argument("--out", default="/home/zixiongsu/steering/cache/mmau_qwen25omni.pt")
    ap.add_argument("--conditions", default="audio,silence,noise,reverse")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_attn", action="store_true")
    args = ap.parse_args()
    conds = args.conditions.split(",")

    t0 = time.time()
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="eager" if not args.no_attn else "sdpa")
    model.eval()
    print(f"model loaded in {time.time()-t0:.1f}s; params={sum(p.numel() for p in model.parameters())/1e9:.2f}B", flush=True)
    layers = model.model.layers
    n_layers = len(layers)
    n_heads = model.config.text_config.num_attention_heads
    letter_ids = torch.tensor([processor.tokenizer.encode(L, add_special_tokens=False)[0] for L in LETTERS], device="cuda")

    # hooks: residual stream at final position after each decoder layer
    resid = {}

    def mk_hook(i):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            resid[i] = h[0, -1, :].detach().to(torch.float16).cpu()
        return hook
    for i, l in enumerate(layers):
        l.register_forward_hook(mk_hook(i))

    table = pq.read_table(args.parquet)
    n = table.num_rows if args.limit <= 0 else min(args.limit, table.num_rows)
    rng = np.random.default_rng(args.seed)

    meta = []
    H = {c: torch.zeros(n, n_layers, model.config.text_config.hidden_size, dtype=torch.float16) for c in conds}
    LOG = {c: torch.zeros(n, len(LETTERS), dtype=torch.float32) for c in conds}
    ATT = torch.zeros(n, n_layers, n_heads, dtype=torch.float16) if not args.no_attn else None
    NTOK = torch.zeros(n, 2, dtype=torch.int32)  # total tokens, audio tokens

    sys_msg = {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]}
    t1 = time.time()
    for i in range(n):
        row = {k: table.column(k)[i].as_py() for k in ["context", "instruction", "choices", "answer", "other_attributes"]}
        choices = list(row["choices"])
        gold = choices.index(row["answer"]) if row["answer"] in choices else -1
        oa = json.loads(row["other_attributes"])
        wav = load_audio(row["context"]["bytes"])
        text = build_text(row["instruction"], choices)
        conv = [sys_msg, {"role": "user", "content": [{"type": "audio", "audio": "x"}, {"type": "text", "text": text}]}]
        prompt = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        meta.append({"i": i, "id": oa.get("id"), "task": oa.get("task"), "category": oa.get("category"),
                     "sub": oa.get("sub-category"), "difficulty": oa.get("difficulty"), "dataset": oa.get("dataset"),
                     "gold": gold, "n_choices": len(choices), "dur": len(wav) / SR})
        for c in conds:
            v = make_variant(wav, c, rng)
            inputs = processor(text=prompt, audio=[v], return_tensors="pt", padding=True, sampling_rate=SR)
            inputs = {k: (t.to("cuda") if torch.is_tensor(t) else t) for k, t in inputs.items()}
            want_attn = (c == "audio") and not args.no_attn
            with torch.inference_mode():
                out = model(**inputs, use_cache=False, output_attentions=want_attn, return_dict=True)
            LOG[c][i] = out.logits[0, -1, letter_ids].float().cpu()
            H[c][i] = torch.stack([resid[j] for j in range(n_layers)])
            if c == "audio":
                ids = inputs["input_ids"][0]
                amask = ids == AUDIO_TOKEN_ID
                NTOK[i, 0] = ids.numel(); NTOK[i, 1] = int(amask.sum())
                if want_attn:
                    # attentions: tuple of (1, H, T, T); take final query row, sum over audio keys
                    ATT[i] = torch.stack([a[0, :, -1, :][:, amask].sum(-1) for a in out.attentions]).to(torch.float16).cpu()
            del out
        if (i + 1) % 25 == 0 or i == n - 1:
            el = time.time() - t1
            acc_a = float(((LOG["audio"][:i + 1, :].argmax(-1)) == torch.tensor([m["gold"] for m in meta])).float().mean())
            print(f"[{i+1}/{n}] {el/(i+1):.2f}s/ex, eta {el/(i+1)*(n-i-1)/60:.1f} min, tokens={int(NTOK[i,0])} audio_tokens={int(NTOK[i,1])}, running acc(audio, argmax over 8 letters)={acc_a:.3f}", flush=True)
        if (i + 1) % 200 == 0:
            torch.save({"meta": meta, "H": {c: H[c][:i+1].clone() for c in conds}, "LOG": {c: LOG[c][:i+1].clone() for c in conds},
                        "ATT": ATT[:i+1].clone() if ATT is not None else None, "NTOK": NTOK[:i+1].clone(), "conds": conds,
                        "letters": LETTERS}, args.out + ".partial")
    torch.save({"meta": meta, "H": H, "LOG": LOG, "ATT": ATT, "NTOK": NTOK, "conds": conds, "letters": LETTERS}, args.out)
    print("saved", args.out, f"total {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
