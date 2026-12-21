"""Model adapters for TFO-02: same prompt templates as cache_multi.py (so audio results match TFO-01), plus
text-only inputs and generation. attn_implementation is configurable (eager when attentions are needed)."""
import os, sys, tempfile
import numpy as np, torch, soundfile as sf
sys.path.insert(0, "/home/zixiongsu/steering")
import cache_multi as cm

SR = cm.SR
LETTERS = cm.LETTERS
SCRATCH = os.environ.get("SCRATCH", "/tmp/claude-1000/s/164617470680/scratchpad")


class Base:
    def letter_ids(self):
        tok = self.processor.tokenizer
        ids = []
        for L in LETTERS:
            t = tok.encode(L, add_special_tokens=False); assert len(t) == 1, (L, t); ids.append(t[0])
        return ids

    def to_cuda(self, inputs):
        return {k: (t.to("cuda") if torch.is_tensor(t) else t) for k, t in inputs.items()}

    @torch.inference_mode()
    def generate(self, inputs, max_new_tokens=160):
        inputs = self.to_cuda(inputs)
        n_in = inputs["input_ids"].shape[1]
        tok = self.processor.tokenizer
        eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
        for s in ["<|im_end|>", "<|endoftext|>", "</s>"]:
            try: i = tok.convert_tokens_to_ids(s)
            except Exception: continue
            if isinstance(i, int) and i >= 0 and i != getattr(tok, "unk_token_id", None) and i not in eos: eos.append(i)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, eos_token_id=eos,
                                  pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else eos[0])
        gen = out[0, n_in:]
        return tok.decode(gen, skip_special_tokens=True).strip(), int(gen.numel()), int(gen.numel() >= max_new_tokens)


class Qwen2Audio(Base):
    def __init__(self, model_id, attn="eager"):
        from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation=attn).eval()
        lm = self.model.language_model
        self.layers = lm.model.layers; self.norm = lm.model.norm; self.lm_head = lm.lm_head; self.embed = lm.model.embed_tokens
        self.audio_tower = self.model.audio_tower
        self.audio_token_id = self.model.config.audio_token_index
        self.n_heads = self.model.config.text_config.num_attention_heads

    def inputs(self, text, wav):
        prompt = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                  "<|im_start|>user\nAudio 1: <|audio_bos|><|AUDIO|><|audio_eos|>\n" + text + "<|im_end|>\n<|im_start|>assistant\n")
        return self.processor(text=prompt, audio=[wav], return_tensors="pt", padding=True, sampling_rate=SR)

    def inputs_text(self, text):
        prompt = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n")
        return self.processor(text=prompt, return_tensors="pt", padding=True)


class QwenOmni(Base):
    def __init__(self, model_id, attn="eager"):
        from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_id)
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation=attn).eval()
        self.layers = self.model.model.layers; self.norm = self.model.model.norm; self.lm_head = self.model.lm_head; self.embed = self.model.model.embed_tokens
        self.audio_tower = self.model.audio_tower
        self.audio_token_id = self.model.config.audio_token_index
        self.n_heads = self.model.config.text_config.num_attention_heads

    def _conv(self, text, with_audio):
        content = ([{"type": "audio", "audio": "x"}] if with_audio else []) + [{"type": "text", "text": text}]
        return [{"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]}, {"role": "user", "content": content}]

    def inputs(self, text, wav):
        prompt = self.processor.apply_chat_template(self._conv(text, True), add_generation_prompt=True, tokenize=False)
        return self.processor(text=prompt, audio=[wav], return_tensors="pt", padding=True, sampling_rate=SR)

    def inputs_text(self, text):
        prompt = self.processor.apply_chat_template(self._conv(text, False), add_generation_prompt=True, tokenize=False)
        return self.processor(text=prompt, return_tensors="pt", padding=True)


class Voxtral(Base):
    def __init__(self, model_id, attn="eager"):
        from transformers import VoxtralForConditionalGeneration, VoxtralProcessor
        self.processor = VoxtralProcessor.from_pretrained(model_id)
        self.model = VoxtralForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation=attn).eval()
        lm = self.model.language_model
        self.layers = lm.model.layers; self.norm = lm.model.norm; self.lm_head = lm.lm_head; self.embed = lm.model.embed_tokens
        self.audio_tower = self.model.audio_tower
        self.audio_token_id = self.model.config.audio_token_id
        self.n_heads = self.model.config.text_config.num_attention_heads
        self.tmpdir = tempfile.mkdtemp(prefix="voxtral2_", dir=SCRATCH)

    def inputs(self, text, wav):
        path = os.path.join(self.tmpdir, "cur.wav"); sf.write(path, wav, SR)
        conv = [{"role": "user", "content": [{"type": "audio", "path": path}, {"type": "text", "text": text}]}]
        return self.processor.apply_chat_template(conv, return_tensors="pt")

    def inputs_text(self, text):
        conv = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        return self.processor.apply_chat_template(conv, return_tensors="pt")


FAMILIES = {"qwen2audio": Qwen2Audio, "qwenomni": QwenOmni, "voxtral": Voxtral}


def load(tag, cfg, attn="eager"):
    mc = cfg["models"][tag]
    return FAMILIES[mc["family"]](mc["hf"], attn=attn)
