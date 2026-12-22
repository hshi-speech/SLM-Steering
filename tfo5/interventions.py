"""Hooks and custom attention for the TFO-05 interventions (MATA, VTI-audio, sink neutralisation, capture)."""
import torch, numpy as np
from transformers import AttentionInterface
from transformers.masking_utils import AttentionMaskInterface, eager_mask
from transformers.models.qwen2.modeling_qwen2 import repeat_kv


class MataState:
    enabled = False; alpha = 0.0; layers = set(); audio_pos = None  # audio_pos: LongTensor of key positions (cuda)
MATA = MataState()


def mata_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Eager attention with MATA: pre-softmax scores of the LAST query row to audio keys multiplied by (1 + alpha) in selected layers."""
    key_states = repeat_kv(key, module.num_key_value_groups); value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if MATA.enabled and getattr(module, "layer_idx", None) in MATA.layers and MATA.audio_pos is not None:
        attn_weights[:, :, -1, MATA.audio_pos] = attn_weights[:, :, -1, MATA.audio_pos] * (1.0 + MATA.alpha)
    if attention_mask is not None:
        am = attention_mask[:, :, :, : key_states.shape[-2]]
        if am.dtype == torch.bool: am = torch.zeros_like(am, dtype=attn_weights.dtype).masked_fill(~am, torch.finfo(attn_weights.dtype).min)
        attn_weights = attn_weights + am.to(attn_weights.dtype)
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous()
    return attn_output, attn_weights


def install_mata(ad, family):
    """Registers the 'mata' attention implementation on the text decoder only (audio tower keeps its own)."""
    try: AttentionInterface.register("mata", mata_attention_forward)
    except Exception: pass
    try: AttentionMaskInterface.register("mata", eager_mask)
    except Exception: pass
    text_cfg = ad.model.model.config if family == "qwenomni" else ad.model.language_model.config
    text_cfg._attn_implementation = "mata"
    for l in ad.layers:
        if hasattr(l.self_attn, "config"): l.self_attn.config._attn_implementation = "mata"


def text_base(ad, family):
    return ad.model.model if family == "qwenomni" else ad.model.language_model.model


class EncoderAdd:
    """Adds alpha * d_l to the output of every audio-encoder layer (all positions)."""
    def __init__(self, ad, dirs, alpha):
        self.handles = []; self.dirs = [torch.tensor(d, dtype=torch.float32, device="cuda") for d in dirs]; self.alpha = alpha
        for i, layer in enumerate(ad.audio_tower.layers):
            self.handles.append(layer.register_forward_hook(self._mk(i)))
    def _mk(self, i):
        def hook(mod, inp, out):
            d = (self.alpha * self.dirs[i])
            if isinstance(out, tuple): return (out[0] + d.to(out[0].dtype),) + tuple(out[1:])
            return out + d.to(out.dtype)
        return hook
    def remove(self):
        for h in self.handles: h.remove()


class EncoderCapture:
    """Captures per-layer encoder outputs as (T, d) float32 CPU tensors (time-mean and norm stats computed by the caller)."""
    def __init__(self, ad, reduce="stats"):
        self.handles = []; self.out = {}; self.reduce = reduce
        for i, layer in enumerate(ad.audio_tower.layers): self.handles.append(layer.register_forward_hook(self._mk(i)))
    def _mk(self, i):
        def hook(mod, inp, out):
            h = (out[0] if isinstance(out, tuple) else out).detach().float(); h = h.reshape(-1, h.shape[-1])
            if self.reduce == "mean": self.out[i] = h.mean(0).cpu()
            elif self.reduce == "stats":
                nrm = h.norm(dim=-1); self.out[i] = {"M": float(nrm.mean()), "F": float((h[1:] - h[:-1]).norm(dim=-1).mean()) if h.shape[0] > 1 else 0.0, "median": float(nrm.median()), "max": float(nrm.max()), "n_out5": int((nrm > 5 * nrm.median()).sum()), "T": int(h.shape[0]),
                                                 "argmax": int(nrm.argmax())}
            else: self.out[i] = h.cpu()
        return hook
    def remove(self):
        for h in self.handles: h.remove()


class InputEmbedHook:
    """Pre-hook on the text decoder base model: edit / capture inputs_embeds at the audio positions."""
    def __init__(self, ad, family, mode, audio_pos=None, direction=None, alpha=0.0):
        self.mode = mode; self.audio_pos = audio_pos; self.direction = None if direction is None else torch.tensor(direction, dtype=torch.float32, device="cuda"); self.alpha = alpha; self.captured = None; self.stats = None
        self.handle = text_base(ad, family).register_forward_pre_hook(self._hook, with_kwargs=True)
    def _hook(self, mod, args, kwargs):
        ie = kwargs.get("inputs_embeds")
        if ie is None or self.audio_pos is None: return None
        pos = self.audio_pos; E = ie[0, pos].float()
        if self.mode == "capture": self.captured = E.mean(0).cpu(); return None
        if self.mode == "sink_neutralize":
            nrm = E.norm(dim=-1); med = nrm.median(); out = nrm > 5 * med
            self.stats = {"n_out": int(out.sum()), "n": int(len(nrm)), "median": float(med), "max": float(nrm.max())}
            if out.any() and (~out).any():
                E2 = E.clone(); E2[out] = E[~out].mean(0); ie = ie.clone(); ie[0, pos] = E2.to(ie.dtype); kwargs["inputs_embeds"] = ie; return (args, kwargs)
            return None
        if self.mode == "add":
            ie = ie.clone(); ie[0, pos] = (E + self.alpha * self.direction).to(ie.dtype); kwargs["inputs_embeds"] = ie; return (args, kwargs)
        return None
    def remove(self): self.handle.remove()


def audio_positions(input_ids, audio_token_id):
    return torch.nonzero(input_ids[0] == audio_token_id).flatten()


def attention_stats(attentions, audio_pos, window, last_k=4):
    """From output_attentions (list of (1,H,Q,K)): per-layer last-token mass on audio, r over the last k layers, saliency over audio tokens (mean over heads and window layers)."""
    r_layers = []; sal = None
    for li, a in enumerate(attentions):
        last = a[0, :, -1, :].float()                       # (H, K)
        mass = last[:, audio_pos].sum(-1).mean().item(); r_layers.append(mass)
        if li in window:
            s = last[:, audio_pos].mean(0); sal = s if sal is None else sal + s
    sal = (sal / len(window)).cpu().numpy() if sal is not None else None
    return np.array(r_layers), float(np.mean(r_layers[-last_k:])), sal
