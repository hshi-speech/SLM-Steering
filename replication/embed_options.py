"""Embed every MMAU option string and question with intfloat/multilingual-e5-small (cached locally)."""
import re, torch, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModel
pre = re.compile(r"^\(([A-Ha-h])\)\s*")
t = pq.read_table("data/mmau/test_mini.parquet", columns=["instruction", "choices", "answer"])
N = t.num_rows
tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small"); m = AutoModel.from_pretrained("intfloat/multilingual-e5-small").cuda().eval()
def emb(texts):
    out = []
    for i in range(0, len(texts), 256):
        b = tok(["query: " + s for s in texts[i:i+256]], padding=True, truncation=True, max_length=128, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            h = m(**b).last_hidden_state; a = b["attention_mask"][..., None].float()
            e = (h * a).sum(1) / a.sum(1); out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
    return torch.cat(out)
OPT = torch.zeros(N, 8, 384); MASK = torch.zeros(N, 8, dtype=torch.bool); gold = torch.zeros(N, dtype=torch.long)
flat, idx = [], []
qs = []
for i in range(N):
    ch = [pre.sub("", c).strip() for c in t.column("choices")[i].as_py()]; ans = pre.sub("", t.column("answer")[i].as_py()).strip()
    gold[i] = ch.index(ans) if ans in ch else -1; qs.append(t.column("instruction")[i].as_py())
    for k, c in enumerate(ch[:8]): flat.append(c); idx.append((i, k)); MASK[i, k] = True
E = emb(flat)
for e, (i, k) in zip(E, idx): OPT[i, k] = e
Q = emb(qs)
torch.save({"OPT": OPT, "MASK": MASK, "gold": gold, "Q": Q}, "cache/opt_emb_e5.pt")
# no-learning baseline: pick the option most similar to the question
sim = torch.einsum("nd,nkd->nk", Q, OPT).masked_fill(~MASK, -9); print("question->option cosine baseline acc:", float((sim.argmax(1) == gold).float().mean()))
print("chance (mean 1/K):", float((1.0 / MASK.sum(1).float()).mean()))
