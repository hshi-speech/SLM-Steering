"""
Design C: contrastive decoding (audio vs silence) outside the letter-MCQ regime, Qwen2-Audio-7B-Instruct.
Part 1 (audio-POPE): yes/no presence questions built from MMAU sound items: gold option (should be YES) and one distractor
  (should be NO). Records yes-vs-no logit margins under audio and silence; CD and calibrated thresholds evaluated offline.
Part 2 (free-form): answer the MMAU question WITHOUT options, greedy decoding, with VCD-style contrastive decoding
  logits = (1+a)*logits_audio - a*logits_silence restricted to tokens with p_audio >= 0.1*max; a in {0, 0.5, 1}.
  Scored by whether the normalised gold option text appears in the output vs. a distractor's text.
"""
import argparse, json, re, time
import numpy as np, torch, pyarrow.parquet as pq
from cache_multi import FAMILIES, load_audio, SR

POPE_SUBS = {"Sound-Based Event Recognition", "Acoustic Source Inference", "Ambient Sound Interpretation", "Eco-Acoustic Knowledge", "Event-Based Sound Reasoning", "Instrumentation", "Musical Genre Reasoning"}
_prefix = re.compile(r"^\(([A-Ha-h])\)\s*")
def norm(s): return re.sub(r"[^a-z0-9 ]", " ", s.lower()).strip()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="Qwen/Qwen2-Audio-7B-Instruct"); ap.add_argument("--family", default="qwen2audio")
    ap.add_argument("--parquet", default="/home/zixiongsu/steering/data/mmau/test_mini.parquet"); ap.add_argument("--out", required=True)
    ap.add_argument("--part", default="pope", choices=["pope", "gen"]); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--max_new", type=int, default=20)
    ap.add_argument("--alphas", default="0,0.5,1.0"); args = ap.parse_args(); dev = "cuda"
    ad = FAMILIES[args.family](args.model); model = ad.model; tok = ad.processor.tokenizer
    table = pq.read_table(args.parquet); N = table.num_rows if args.limit <= 0 else min(args.limit, table.num_rows)
    yes_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ["Yes", "yes", " Yes", " yes"]]; no_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ["No", "no", " No", " no"]]
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    def prep(text, wav):
        inp = ad.inputs(text, wav); return {k: (t.to(dev) if torch.is_tensor(t) else t) for k, t in inp.items()}
    recs = []; t0 = time.time(); alphas = [float(x) for x in args.alphas.split(",")]
    for i in range(N):
        row = {k: table.column(k)[i].as_py() for k in ["context", "instruction", "choices", "answer", "other_attributes"]}
        oa = json.loads(row["other_attributes"]); choices = [_prefix.sub("", c).strip() for c in row["choices"]]; gold_txt = _prefix.sub("", row["answer"]).strip()
        if gold_txt not in choices: continue
        if args.part == "pope":
            if oa["sub-category"] not in POPE_SUBS: continue
            wav = load_audio(row["context"]["bytes"]); sil = np.zeros_like(wav); distract = [c for c in choices if c != gold_txt][0]
            for lab, txt in [(1, gold_txt), (0, distract)]:
                q = f"Can the following be heard in the audio: {txt}? Answer yes or no."
                m = {}
                for cond, w in [("audio", wav), ("silence", sil)]:
                    with torch.inference_mode(): lg = model(**prep(q, w), use_cache=False, return_dict=True).logits[0, -1].float()
                    m[cond] = float(torch.logsumexp(lg[yes_ids], 0) - torch.logsumexp(lg[no_ids], 0))
                    m[cond + "_top1_yesno"] = int(lg.argmax()) in set(yes_ids + no_ids)
                recs.append({"i": i, "task": oa["task"], "sub": oa["sub-category"], "label": lab, "text": txt, **m})
        else:
            wav = load_audio(row["context"]["bytes"]); q = f"{row['instruction']}\nAnswer briefly."
            ia = prep(q, wav); is_ = prep(q, np.zeros_like(wav)); outs = {}
            for al in alphas:
                with torch.inference_mode():
                    oa_ = model(**ia, use_cache=True, return_dict=True); os_ = model(**is_, use_cache=True, return_dict=True) if al > 0 else None
                    pa, ps = oa_.past_key_values, (os_.past_key_values if os_ is not None else None)
                    la, ls = oa_.logits[0, -1].float(), (os_.logits[0, -1].float() if os_ is not None else None)
                    ma = ia["attention_mask"].clone(); ms = is_["attention_mask"].clone(); gen = []
                    for step in range(args.max_new):
                        if al > 0:
                            pa_ = torch.softmax(la, -1); keep = pa_ >= 0.1 * pa_.max(); comb = (1 + al) * la - al * ls; comb[~keep] = -float("inf"); nxt = int(comb.argmax())
                        else: nxt = int(la.argmax())
                        gen.append(nxt)
                        if nxt in eos: break
                        t = torch.tensor([[nxt]], device=dev); ma = torch.cat([ma, torch.ones_like(ma[:, :1])], 1)
                        oa_ = model(input_ids=t, attention_mask=ma, past_key_values=pa, use_cache=True, return_dict=True); pa = oa_.past_key_values; la = oa_.logits[0, -1].float()
                        if al > 0:
                            ms = torch.cat([ms, torch.ones_like(ms[:, :1])], 1)
                            os_ = model(input_ids=t, attention_mask=ms, past_key_values=ps, use_cache=True, return_dict=True); ps = os_.past_key_values; ls = os_.logits[0, -1].float()
                txt = tok.decode([g for g in gen if g not in eos], skip_special_tokens=True).strip(); outs[str(al)] = txt
            ng = norm(gold_txt); no_ = {k: norm(v) for k, v in outs.items()}
            recs.append({"i": i, "task": oa["task"], "sub": oa["sub-category"], "gold": gold_txt, "choices": choices, "outputs": outs,
                         "hit_gold": {k: (ng in v) for k, v in no_.items()}, "hit_distractor": {k: any(norm(c) in v for c in choices if c != gold_txt) for k, v in no_.items()}})
        if len(recs) and (len(recs) % 50 == 0 or i == N - 1):
            el = time.time() - t0
            if args.part == "pope":
                ya = np.array([r["audio"] > 0 for r in recs]); lab = np.array([r["label"] for r in recs]); print(f"[{i+1}/{N}] {len(recs)} recs {el/60:.1f}min acc(audio, thr0)={float((ya == lab).mean()):.3f} yes-rate on distractors={float(ya[lab==0].mean()):.3f}", flush=True)
            else:
                print(f"[{i+1}/{N}] {len(recs)} recs {el/60:.1f}min hit_gold " + " ".join(f"a={k}:{np.mean([r['hit_gold'][k] for r in recs]):.3f}" for k in recs[0]["hit_gold"]) + " | distractor " + " ".join(f"a={k}:{np.mean([r['hit_distractor'][k] for r in recs]):.3f}" for k in recs[0]["hit_distractor"]), flush=True)
    json.dump(recs, open(args.out, "w")); print("saved", args.out, len(recs), f"{(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
