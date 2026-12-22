"""Model adapters for TFO-03: arbitrary interleavings of independent audio segments and text segments.
B (= X, 'Q\\nO') reproduces the TFO-01 P0 prompt exactly for all three models (checked in smoke.py)."""
import os, sys, tempfile, time
import numpy as np, torch, soundfile as sf
from .common import CFG, LETTERS
from .prompts import render_text_parts

SR = 16000
SCRATCH = os.environ.get("SCRATCH", "/tmp/claude-1000/s/164617470680/scratchpad")
SYS = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
END = "<|im_end|>\n<|im_start|>assistant\n"


class Base:
    def letter_ids(self):
        tok = self.processor.tokenizer; ids = []
        for L in LETTERS:
            t = tok.encode(L, add_special_tokens=False); assert len(t) == 1, (L, t); ids.append(t[0])
        return ids

    def to_cuda(self, inputs):
        return {k: (t.to("cuda") if torch.is_tensor(t) else t) for k, t in inputs.items()}

    @torch.inference_mode()
    def forward_letters(self, inputs, letter_ids_t):
        """Returns (letter logits (8,), top1 token id, n_tokens, n_audio_tokens, seconds)."""
        inputs = self.to_cuda(inputs); torch.cuda.synchronize(); t0 = time.time()
        out = self.model(**inputs, use_cache=False, return_dict=True)
        torch.cuda.synchronize(); dt = time.time() - t0
        lg = out.logits[0, -1]; ids = inputs["input_ids"][0]
        return lg[letter_ids_t].float().cpu().numpy(), int(lg.argmax()), int(ids.numel()), int((ids == self.audio_token_id).sum()), dt

    def position_ids(self, inputs):
        """Default 1-D positions (Qwen2-Audio, Voxtral)."""
        T = inputs["input_ids"].shape[1]; return torch.arange(T)[None]


class Qwen2Audio(Base):
    def __init__(self, model_id, attn="sdpa"):
        from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation=attn).eval()
        lm = self.model.language_model
        self.layers = lm.model.layers; self.audio_tower = self.model.audio_tower; self.projector = self.model.multi_modal_projector
        self.audio_token_id = self.model.config.audio_token_index

    def inputs(self, segments):
        parts = render_text_parts(segments); s = SYS; wavs = []
        for k, v in parts:
            if k == "audio": s += "Audio 1: <|audio_bos|><|AUDIO|><|audio_eos|>\n"; wavs.append(v)
            else: s += v
        s += END
        return self.processor(text=s, audio=wavs, return_tensors="pt", padding=True, sampling_rate=SR) if wavs else self.processor(text=s, return_tensors="pt", padding=True)


class QwenOmni(Base):
    def __init__(self, model_id, attn="sdpa"):
        from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_id)
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation=attn).eval()
        self.layers = self.model.model.layers; self.audio_tower = self.model.audio_tower; self.projector = None
        self.audio_token_id = self.model.config.audio_token_index

    def inputs(self, segments):
        parts = render_text_parts(segments); s = SYS; wavs = []
        for k, v in parts:
            if k == "audio": s += "<|audio_bos|><|AUDIO|><|audio_eos|>"; wavs.append(v)
            else: s += v
        s += END
        return self.processor(text=s, audio=wavs, return_tensors="pt", padding=True, sampling_rate=SR) if wavs else self.processor(text=s, return_tensors="pt", padding=True)

    def position_ids(self, inputs):
        inp = self.to_cuda(inputs)
        afl = inp["feature_attention_mask"].sum(-1) if "feature_attention_mask" in inp else None
        pos, _ = self.model.get_rope_index(inp["input_ids"], None, None, inp["attention_mask"], False, afl, None)
        return pos.cpu()  # (3, B, T)


class Voxtral(Base):
    def __init__(self, model_id, attn="sdpa"):
        from transformers import VoxtralForConditionalGeneration, VoxtralProcessor
        self.processor = VoxtralProcessor.from_pretrained(model_id)
        self.model = VoxtralForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation=attn).eval()
        lm = self.model.language_model
        self.layers = lm.model.layers; self.audio_tower = self.model.audio_tower; self.projector = self.model.multi_modal_projector
        self.audio_token_id = self.model.config.audio_token_id
        self.tmpdir = tempfile.mkdtemp(prefix="voxtral3_", dir=SCRATCH)

    def inputs(self, segments):
        # The Mistral chat template joins adjacent text content items with a blank line, so adjacent text segments are
        # merged into ONE text item first; B then renders exactly as the TFO-01 P0 prompt (checked in smoke.py).
        parts = render_text_parts(segments); content = []; n = 0
        for k, v in parts:
            if k == "audio":
                path = os.path.join(self.tmpdir, f"seg{n}.wav"); sf.write(path, v, SR); content.append({"type": "audio", "path": path}); n += 1
            elif content and content[-1]["type"] == "text": content[-1]["text"] += v
            else: content.append({"type": "text", "text": v})
        return self.processor.apply_chat_template([{"role": "user", "content": content}], return_tensors="pt")


FAMILIES = {"qwen2audio": Qwen2Audio, "qwenomni": QwenOmni, "voxtral": Voxtral}

def load(tag, attn="sdpa"):
    mc = CFG["models"][tag]; return FAMILIES[mc["family"]](mc["hf"], attn=attn)
