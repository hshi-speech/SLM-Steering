"""Logit lens with the model's native final norm and LM head, from cached final-position residuals."""
import torch


def rmsnorm(h, g, eps):
    return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * g


def lens_logits(H, head, device="cuda", chunk=64):
    """H: (R, L, d) fp16/bf16 cpu tensor; head: {'W': (8,d), 'g': (d,), 'eps'}. Returns (R, L, 8) fp32 cpu."""
    W = head["W"].to(device).float(); g = head["g"].to(device).float(); eps = float(head.get("eps", 1e-6))
    out = torch.empty(H.shape[0], H.shape[1], W.shape[0], dtype=torch.float32)
    for s in range(0, H.shape[0], chunk):
        h = H[s:s + chunk].to(device).float()
        out[s:s + chunk] = (rmsnorm(h, g, eps) @ W.T).cpu()
    return out


def masked_argmax(x, K):
    """x: (..., 8) tensor; K: int or (R,) tensor of valid option counts."""
    m = torch.arange(x.shape[-1])[None] < torch.as_tensor(K).reshape(-1, 1)
    while m.dim() < x.dim(): m = m.unsqueeze(1)
    return x.masked_fill(~m, -1e9).argmax(-1)
