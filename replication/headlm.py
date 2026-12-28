"""Load only the final RMSNorm weight and the lm_head rows for option letters A..H."""
import json, torch
from safetensors import safe_open

SNAP = "/home/zixiongsu/.cache/huggingface/hub/models--Qwen--Qwen2.5-Omni-7B/snapshots/ae9e1690543ffd5c0221dc27f79834d0294cba00/"
LETTER_IDS = [32, 33, 34, 35, 36, 37, 38, 39]
EPS = 1e-6


def load_head(device="cpu"):
    idx = json.load(open(SNAP + "model.safetensors.index.json"))["weight_map"]
    out = {}
    for key in ["thinker.lm_head.weight", "thinker.model.norm.weight"]:
        with safe_open(SNAP + idx[key], framework="pt", device="cpu") as f:
            if "lm_head" in key:
                out["W"] = f.get_slice(key)[LETTER_IDS].to(torch.float32)   # (8, d)
            else:
                out["g"] = f.get_tensor(key).to(torch.float32)              # (d,)
    return {k: v.to(device) for k, v in out.items()}


def letter_logits(h, head):
    """h: (..., d) float32 pre-norm final residual -> (..., 8) letter logits, mimicking bf16 model numerics loosely."""
    var = h.pow(2).mean(-1, keepdim=True)
    hn = h * torch.rsqrt(var + head.get("eps", EPS)) * head["g"]
    return hn @ head["W"].T
