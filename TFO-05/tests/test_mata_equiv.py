"""GPU check: the 'mata' attention path with alpha = 0 reproduces eager B logits; alpha > 0 changes only when audio positions are set."""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tfo5.common import CFG, items, table, load_audio, build_QO, load_model, mata_layers
from tfo5.interventions import MATA, install_mata, audio_positions
tag = sys.argv[1] if len(sys.argv) > 1 else "omni3b"; fam = CFG["models"][tag]["family"]
ad = load_model(tag, attn="eager"); lid = torch.tensor(ad.letter_ids(), device="cuda"); it = items(); ctx = table().column("context").to_pylist()
m = it[0]; wav = load_audio(ctx[0]["bytes"]); Q, O = build_QO(m["question"], m["choices"]); inp = ad.to_cuda(ad.inputs([("audio", wav), ("text", Q), ("text", O)]))
with torch.inference_mode(): ref = ad.model(**inp, use_cache=False, return_dict=True).logits[0, -1, lid].float().cpu().numpy()
install_mata(ad, fam); MATA.enabled = True; MATA.alpha = 0.0; MATA.layers = set(mata_layers(len(ad.layers))); MATA.audio_pos = audio_positions(inp["input_ids"], ad.audio_token_id)
with torch.inference_mode(): z0 = ad.model(**inp, use_cache=False, return_dict=True).logits[0, -1]
MATA.alpha = 0.1
with torch.inference_mode(): z1 = ad.model(**inp, use_cache=False, return_dict=True).logits[0, -1]
print("alpha=0 max|diff| vs eager:", float(np.abs(z0[lid].float().cpu().numpy() - ref).max()), "| alpha=0.1 letter logits diff:", float((z1[lid] - z0[lid]).abs().max()), "| top1 letter?", int(z1.argmax()) in set(ad.letter_ids()), "| layers", sorted(MATA.layers))
