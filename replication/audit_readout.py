"""
Information audit, part 1 (cache-only): how much of the gold answer is linearly decodable at the FINAL prompt
position, layer by layer, under audio / silence / noise and from the audio-silence delta, versus what the model's own
readout (lm_head) extracts. Part 2: logit lens. Part 3: correctness ("am I right?") probe AUC. Part 4: error taxonomy
(audio hurt / ignored / misheard / fixed) per sub-category.
"""
import argparse, json, collections
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from probes import folds_for, cv_predict, nested_predict, masked_argmax, LAMS

def rmsnorm(h, g, eps): return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * g

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--head", default=None, help="fallback head file for caches without one")
    args = ap.parse_args()
    d = torch.load(args.cache, map_location="cpu", weights_only=False); meta = d["meta"]; N = len(meta)
    dev = "cuda"
    gold = torch.tensor([m["gold"] for m in meta], device=dev); ncs = torch.tensor([m["n_choices"] for m in meta], device=dev)
    task = np.array([m["task"] for m in meta]); sub = np.array([m["sub"] for m in meta])
    Y = torch.nn.functional.one_hot(gold.clamp_min(0), 8).float()
    H = {c: d["H"][c].to(dev).float() for c in d["H"]}; L = H["audio"].shape[1]
    H["delta_sil"] = H["audio"] - H["silence"]
    if "noise" in d["H"]: H["delta_noise"] = H["audio"] - H["noise"]
    LOG = {c: d["LOG"][c].to(dev) for c in d["LOG"]}
    pred_model = {c: masked_argmax(LOG[c], ncs) for c in LOG}
    correct = {c: (pred_model[c] == gold) for c in LOG}
    acc_model = {c: float(correct[c].float().mean()) for c in LOG}
    print("model acc:", {k: round(v, 3) for k, v in acc_model.items()}, flush=True)
    # head for logit lens
    if d.get("head") is not None: head = d["head"]
    else: head = torch.load(args.head, map_location="cpu", weights_only=False)
    W = head["W"].to(dev).float(); g = head["g"].to(dev).float(); eps = float(head.get("eps", 1e-6))
    lens = []
    for l in range(L):
        lg = rmsnorm(H["audio"][:, l], g, eps) @ W.T; lens.append(float((masked_argmax(lg, ncs) == gold).float().mean()))
    print("logit lens acc by layer:", [round(x, 3) for x in lens], flush=True)

    folds = folds_for(task, 5, seed=0)
    score = lambda P, idx: float((masked_argmax(P, ncs[idx]) == gold[idx]).float().mean())
    R = {"model": d.get("model"), "N": N, "L": L, "acc_model": acc_model, "logit_lens": lens, "probe": {}, "nested": {}, "per_example": {}}
    conds = ["audio", "silence", "noise", "delta_sil", "delta_noise"] if "noise" in H else ["audio", "silence", "delta_sil"]
    for c in conds:
        accs = []; preds_by_layer = {}
        Xs = {l: H[c][:, l] for l in range(L)}
        for l in range(L):
            P, lam = cv_predict(Xs[l], Y, folds, score, strata=task)
            p = masked_argmax(P, ncs); accs.append(float((p == gold).float().mean())); preds_by_layer[l] = p
        P, chosen, tabs = nested_predict(Xs, Y, folds, score, strata=task)
        p = masked_argmax(P, ncs); acc_nested = float((p == gold).float().mean())
        R["probe"][c] = accs; R["nested"][c] = {"acc": acc_nested, "chosen": [(int(k), float(lm)) for k, lm in chosen]}
        R["per_example"][c] = {"nested": p.cpu().tolist(), "last_layer": preds_by_layer[L - 1].cpu().tolist(),
                               "best_layer_fixed": preds_by_layer[int(np.argmax(accs))].cpu().tolist(), "best_layer_idx": int(np.argmax(accs))}
        print(f"probe[{c}] by layer: {[round(a, 3) for a in accs]} | nested {acc_nested:.3f} chosen {chosen}", flush=True)

    # calibration controls: probe on the model's own letter logits (8-d) and on [audio, silence] logits (16-d);
    # anything a representation probe gains beyond these is information the lm_head readout does not use.
    R["calib"] = {}
    for name, X in [("logits_audio", LOG["audio"]), ("logits_audio_silence", torch.cat([LOG["audio"], LOG["silence"]], 1)),
                    ("logits_all", torch.cat([LOG[c] for c in LOG], 1))]:
        P, _ = cv_predict(X, Y, folds, score, strata=task); p = masked_argmax(P, ncs)
        R["calib"][name] = float((p == gold).float().mean()); R["per_example"][name] = {"nested": p.cpu().tolist()}
    print("calibration controls:", R["calib"], flush=True)
    conds_all = conds + list(R["calib"])
    # correctness probe ("does the model know it is wrong?") - ridge to ±1, AUC
    yc = correct["audio"].float()[:, None] * 2 - 1
    R["correctness_auc"] = {}
    for c in ["audio", "delta_sil"]:
        aucs = []
        for l in range(L):
            P, _ = cv_predict(H[c][:, l], yc, folds, lambda P, idx: roc_auc_score(correct["audio"][idx].cpu().numpy(), P[:, 0].cpu().numpy()), strata=task)
            aucs.append(float(roc_auc_score(correct["audio"].cpu().numpy(), P[:, 0].cpu().numpy())))
        R["correctness_auc"][c] = aucs; print(f"correctness AUC [{c}]:", [round(a, 3) for a in aucs], flush=True)
    # attention-based listening score AUC for reference (sum of audio attention over all heads at each layer)
    if "ATT" in d:
        att = d["ATT"].float(); tot = att.sum(-1)  # (N, L)
        R["att_mass_auc"] = [float(roc_auc_score(correct["audio"].cpu().numpy(), tot[:, l].numpy())) for l in range(L)]

    # error taxonomy
    pa, ps = pred_model["audio"], pred_model["silence"]; ca, cs = correct["audio"], correct["silence"]
    cat = np.full(N, "", dtype=object)
    cat[(ca & cs).cpu().numpy()] = "both_right"; cat[(ca & ~cs).cpu().numpy()] = "fixed_by_audio"; cat[(~ca & cs).cpu().numpy()] = "audio_hurt"
    cat[(~ca & ~cs & (pa == ps)).cpu().numpy()] = "ignored"; cat[(~ca & ~cs & (pa != ps)).cpu().numpy()] = "misheard"
    R["taxonomy"] = dict(collections.Counter(cat.tolist()))
    R["taxonomy_sub"] = {s: dict(collections.Counter(cat[sub == s].tolist())) for s in sorted(set(sub))}
    R["category"] = cat.tolist()
    # per sub-category: model acc (audio, silence), probe acc (audio/silence/delta at nested selection), n
    R["sub_table"] = {}
    for s in sorted(set(sub)):
        m = torch.as_tensor(sub == s, device=dev); row = {"n": int(m.sum()), "task": str(task[sub == s][0]),
            "model_audio": float(ca[m].float().mean()), "model_silence": float(cs[m].float().mean())}
        for c in conds_all:
            p = torch.tensor(R["per_example"][c]["nested"], device=dev); row[f"probe_{c}"] = float((p[m] == gold[m]).float().mean())
        R["sub_table"][s] = row
    R["task_table"] = {}
    for t in sorted(set(task)):
        m = torch.as_tensor(task == t, device=dev); row = {"n": int(m.sum()), "model_audio": float(ca[m].float().mean()), "model_silence": float(cs[m].float().mean())}
        for c in conds_all:
            p = torch.tensor(R["per_example"][c]["nested"], device=dev); row[f"probe_{c}"] = float((p[m] == gold[m]).float().mean())
        R["task_table"][t] = row
    R["meta_sub"] = sub.tolist(); R["meta_task"] = task.tolist(); R["gold"] = gold.cpu().tolist()
    R["pred_audio"] = pa.cpu().tolist(); R["pred_silence"] = ps.cpu().tolist()
    json.dump(R, open(args.out, "w"))
    print("saved", args.out)

if __name__ == "__main__":
    main()
