"""
Multi-model version of mmau_cache.py. Supported families:
  qwen2audio : Qwen/Qwen2-Audio-7B-Instruct, mispeech/r1-aqa
  qwenomni   : Qwen/Qwen2.5-Omni-7B, Qwen/Qwen2.5-Omni-3B  (Thinker only)
Caches at the final prompt position: residual after each decoder layer, option-letter logits,
per-head attention mass on audio tokens (audio condition), plus the final norm weight and the
lm_head rows for the letters so steering can be evaluated offline.
"""
import argparse, io, json, re, time
import numpy as np
import torch
import soundfile as sf
import librosa
import pyarrow.parquet as pq
from transformers import AutoProcessor

LETTERS = "ABCDEFGH"
SR = 16000
_prefix = re.compile(r"^\(([A-Ha-h])\)\s*")


def load_audio(b):
    data, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    if sr != SR:
        data = librosa.resample(data, orig_sr=sr, target_sr=SR)
    return data.astype(np.float32)


def make_variant(wav, cond, rng):
    if cond == "audio": return wav
    if cond == "silence": return np.zeros_like(wav)
    if cond == "noise": return (rng.standard_normal(len(wav)) * 0.01).astype(np.float32)
    if cond == "reverse": return wav[::-1].copy()
    if cond == "shuffle":
        seg = SR; n = len(wav) // seg
        parts = [wav[i * seg:(i + 1) * seg] for i in range(n)]; tail = wav[n * seg:]
        rng.shuffle(parts); return np.concatenate(parts + [tail]).astype(np.float32)
    raise ValueError(cond)


PROMPT_STYLE = "P0"

def build_text(question, choices, style=None):
    style = style or PROMPT_STYLE
    clean = [_prefix.sub('', c).strip() for c in choices]
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(clean))
    opts_par = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(clean))
    if style == "P0":   # ours
        return (f"{question}\nPlease choose the answer from the following options:\n{opts}\n"
                f"Answer with the option's letter from the given choices directly.")
    if style == "P1":   # MMAU-native option format, no answer-format instruction
        return f"{question}\n{opts_par}"
    if style == "P2":   # classic eval harness format
        return f"{question}\nOptions:\n{opts}\nAnswer:"
    if style == "P3":   # explicit letter instruction, different wording
        return f"{question}\n{opts}\nRespond with only the letter (A, B, C, or D) of the correct option."
    raise ValueError(style)


class QwenOmni:
    def __init__(self, model_id):
        from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_id)
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager").eval()
        self.layers = self.model.model.layers; self.norm = self.model.model.norm; self.lm_head = self.model.lm_head
        self.audio_token_id = self.model.config.audio_token_index
        self.n_heads = self.model.config.text_config.num_attention_heads

    def inputs(self, text, wav):
        conv = [{"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
                {"role": "user", "content": [{"type": "audio", "audio": "x"}, {"type": "text", "text": text}]}]
        prompt = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        return self.processor(text=prompt, audio=[wav], return_tensors="pt", padding=True, sampling_rate=SR)


class Qwen2Audio:
    def __init__(self, model_id):
        from transformers import Qwen2AudioForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager").eval()
        lm = self.model.language_model
        self.layers = lm.model.layers; self.norm = lm.model.norm; self.lm_head = lm.lm_head
        self.audio_token_id = self.model.config.audio_token_index
        self.n_heads = self.model.config.text_config.num_attention_heads

    def inputs(self, text, wav):
        # identical to Qwen2-Audio-Instruct's processor chat template output
        prompt = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                  "<|im_start|>user\nAudio 1: <|audio_bos|><|AUDIO|><|audio_eos|>\n" + text + "<|im_end|>\n"
                  "<|im_start|>assistant\n")
        return self.processor(text=prompt, audio=[wav], return_tensors="pt", padding=True, sampling_rate=SR)


class Voxtral:
    """mistralai/Voxtral-Mini-3B-2507 (Llama-style LLM, Whisper encoder, audio padded to 30 s chunks of 375 tokens)."""
    def __init__(self, model_id):
        import os, tempfile
        from transformers import VoxtralForConditionalGeneration, VoxtralProcessor
        self.processor = VoxtralProcessor.from_pretrained(model_id)
        self.model = VoxtralForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager").eval()
        lm = self.model.language_model
        self.layers = lm.model.layers; self.norm = lm.model.norm; self.lm_head = lm.lm_head
        self.audio_token_id = self.model.config.audio_token_id
        self.n_heads = self.model.config.text_config.num_attention_heads
        self.letter_prefixes = ["", " "]
        self.tmpdir = tempfile.mkdtemp(prefix="voxtral_", dir=os.environ.get("SCRATCH", "/tmp/claude-1000/s/164617470680/scratchpad"))

    def inputs(self, text, wav):
        import os
        path = os.path.join(self.tmpdir, "cur.wav")
        sf.write(path, wav, SR)
        conv = [{"role": "user", "content": [{"type": "audio", "path": path}, {"type": "text", "text": text}]}]
        return self.processor.apply_chat_template(conv, return_tensors="pt")


FAMILIES = {"qwenomni": QwenOmni, "qwen2audio": Qwen2Audio, "voxtral": Voxtral}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--family", required=True, choices=list(FAMILIES))
    ap.add_argument("--parquet", default="/home/zixiongsu/steering/data/mmau/test_mini.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default="audio,silence,noise,reverse")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", default="P0", choices=["P0", "P1", "P2", "P3"])
    ap.add_argument("--rotate", action="store_true", help="rotate option order so the gold position cycles uniformly over A..K (position-prior control)")
    args = ap.parse_args()
    conds = args.conditions.split(",")
    global PROMPT_STYLE; PROMPT_STYLE = args.prompt

    t0 = time.time()
    ad = FAMILIES[args.family](args.model)
    model = ad.model
    nL = len(ad.layers); nH = ad.n_heads; d_model = ad.norm.weight.numel()
    print(f"model {args.model} loaded in {time.time()-t0:.1f}s; params={sum(p.numel() for p in model.parameters())/1e9:.2f}B; layers={nL} heads={nH} d={d_model}", flush=True)
    tok = ad.processor.tokenizer
    prefixes = getattr(ad, "letter_prefixes", [""])
    letter_ids_by_prefix = {}
    for pre in prefixes:
        ids_ = []
        for L in LETTERS:
            ids = tok.encode(pre + L, add_special_tokens=False); assert len(ids) == 1, (pre + L, ids); ids_.append(ids[0])
        letter_ids_by_prefix[pre] = torch.tensor(ids_, device="cuda")
    letter_ids_t = letter_ids_by_prefix[prefixes[0]]
    head = {"W": ad.lm_head.weight[letter_ids_t].detach().float().cpu(), "g": ad.norm.weight.detach().float().cpu(),
            "eps": float(getattr(ad.norm, "variance_epsilon", getattr(ad.norm, "eps", 1e-6)))}
    head_alt = ({"W": ad.lm_head.weight[letter_ids_by_prefix[prefixes[1]]].detach().float().cpu()} if len(prefixes) > 1 else None)

    resid = {}
    def mk_hook(i):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            resid[i] = h[0, -1, :].detach().to(torch.float16).cpu()
        return hook
    for i, l in enumerate(ad.layers):
        l.register_forward_hook(mk_hook(i))

    table = pq.read_table(args.parquet)
    n = table.num_rows if args.limit <= 0 else min(args.limit, table.num_rows)
    rng = np.random.default_rng(args.seed)
    meta = []
    H = {c: torch.zeros(n, nL, d_model, dtype=torch.float16) for c in conds}
    LOG = {c: torch.zeros(n, len(LETTERS), dtype=torch.float32) for c in conds}
    LOG_alt = {c: torch.zeros(n, len(LETTERS), dtype=torch.float32) for c in conds} if len(prefixes) > 1 else None
    TOP1 = torch.zeros(n, dtype=torch.long)
    ATT = torch.zeros(n, nL, nH, dtype=torch.float16)
    NTOK = torch.zeros(n, 2, dtype=torch.int32)

    t1 = time.time()
    for i in range(n):
        row = {k: table.column(k)[i].as_py() for k in ["context", "instruction", "choices", "answer", "other_attributes"]}
        choices = list(row["choices"]); gold = choices.index(row["answer"]) if row["answer"] in choices else -1
        if args.rotate and gold >= 0:
            K = len(choices); p = i % K; choices = [choices[(j - p + gold) % K] for j in range(K)]; gold = p
        oa = json.loads(row["other_attributes"]); wav = load_audio(row["context"]["bytes"])
        text = build_text(row["instruction"], choices)
        meta.append({"i": i, "id": oa.get("id"), "task": oa.get("task"), "category": oa.get("category"), "sub": oa.get("sub-category"),
                     "difficulty": oa.get("difficulty"), "dataset": oa.get("dataset"), "gold": gold, "n_choices": len(choices), "dur": len(wav) / SR})
        for c in conds:
            inputs = ad.inputs(text, make_variant(wav, c, rng))
            inputs = {k: (t.to("cuda") if torch.is_tensor(t) else t) for k, t in inputs.items()}
            want_attn = c == "audio"
            with torch.inference_mode():
                out = model(**inputs, use_cache=False, output_attentions=want_attn, return_dict=True)
            LOG[c][i] = out.logits[0, -1, letter_ids_t].float().cpu()
            if LOG_alt is not None:
                LOG_alt[c][i] = out.logits[0, -1, letter_ids_by_prefix[prefixes[1]]].float().cpu()
            H[c][i] = torch.stack([resid[j] for j in range(nL)])
            if c == "audio":
                TOP1[i] = int(out.logits[0, -1].argmax())
                ids = inputs["input_ids"][0]; amask = ids == ad.audio_token_id
                NTOK[i, 0] = ids.numel(); NTOK[i, 1] = int(amask.sum())
                ATT[i] = torch.stack([a[0, :, -1, :][:, amask].sum(-1) for a in out.attentions]).to(torch.float16).cpu()
            del out
        if (i + 1) % 50 == 0 or i == n - 1:
            el = time.time() - t1
            g = torch.tensor([m["gold"] for m in meta]); ncs = torch.tensor([m["n_choices"] for m in meta])
            msk = torch.arange(8)[None] < ncs[:, None]
            acc = float((LOG["audio"][:i + 1].masked_fill(~msk, -1e9).argmax(-1) == g).float().mean())
            print(f"[{i+1}/{n}] {el/(i+1):.2f}s/ex, eta {el/(i+1)*(n-i-1)/60:.1f} min, tokens={int(NTOK[i,0])} audio_tokens={int(NTOK[i,1])}, running acc(audio)={acc:.3f}", flush=True)
    in_letters = float(sum(int(t) in set(letter_ids_t.tolist()) for t in TOP1.tolist()) / n)
    print(f"fraction of examples whose top-1 next token is an option letter (audio): {in_letters:.3f}; top-1 ids sample: {TOP1[:10].tolist()}", flush=True)
    torch.save({"meta": meta, "H": H, "LOG": LOG, "LOG_alt": LOG_alt, "TOP1": TOP1, "ATT": ATT, "NTOK": NTOK, "conds": conds, "letters": LETTERS,
                "head": head, "head_alt": head_alt, "model": args.model, "family": args.family, "prompt": args.prompt, "rotate": args.rotate}, args.out)
    print("saved", args.out, f"total {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
