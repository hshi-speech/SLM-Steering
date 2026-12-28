"""
Information audit, part 2: is the CONTENT needed to pick the gold option linearly present in the audio-token stream
(question-free), in the text positions, and at the final position? Probe = ridge map from a pooled hidden state to the
e5 embedding of the gold option; prediction = option with the highest cosine to the mapped vector (chance = 1/K).
Also closed-set nuisance probes (task domain, source dataset) from the audio-token mean.
"""
import argparse, json, collections
import numpy as np, torch
from probes import folds_for, cv_predict, nested_predict, DualRidge, LAMS

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tok", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--layers", default="all")
    args = ap.parse_args(); dev = "cuda"
    T = torch.load(args.tok, map_location="cpu", weights_only=False); C = torch.load(args.cache, map_location="cpu", weights_only=False)
    E = torch.load("cache/opt_emb_e5.pt", map_location="cpu", weights_only=False)
    meta = T["meta"]; N = len(meta); assert [m["id"] for m in meta] == [m["id"] for m in C["meta"]]
    OPT = E["OPT"].to(dev); MASK = E["MASK"].to(dev); gold = E["gold"].to(dev); assert torch.equal(gold.cpu(), torch.tensor([m["gold"] for m in meta]))
    task = np.array([m["task"] for m in meta]); sub = np.array([m["sub"] for m in meta]); dset = np.array([m["dataset"] for m in meta])
    Ygold = OPT[torch.arange(N, device=dev), gold.clamp_min(0)]  # (N, 384)
    feats = {"audio_tokens_mean": T["AMEAN"], "audio_tokens_last": T["ALAST"], "text_mean": T["TMEAN"],
             "final_audio": C["H"]["audio"], "final_silence": C["H"]["silence"], "final_delta": C["H"]["audio"].float() - C["H"]["silence"].float()}
    L = T["AMEAN"].shape[1]; layers = list(range(L)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    ncs = torch.tensor([m["n_choices"] for m in meta], device=dev)
    LOG = C["LOG"]["audio"].to(dev); m8 = torch.arange(8, device=dev)[None] < ncs[:, None]
    model_pred = LOG.masked_fill(~m8, -1e9).argmax(1); model_corr = (model_pred == gold)
    def rank_pred(P, idx):
        Pn = torch.nn.functional.normalize(P, dim=-1); sim = torch.einsum("nd,nkd->nk", Pn, OPT[idx]).masked_fill(~MASK[idx], -9)
        return sim.argmax(1)
    score = lambda P, idx: float((rank_pred(P, idx) == gold[idx]).float().mean())
    folds = folds_for(task, 5, seed=0)
    sim_q = torch.einsum("nd,nkd->nk", E["Q"].to(dev), OPT).masked_fill(~MASK, -9); q_pred = sim_q.argmax(1)
    R = {"model": T["model"], "N": N, "L": L, "chance": float((1.0 / MASK.sum(1).float()).mean()), "model_acc": float(model_corr.float().mean()),
         "question_cosine_acc": float((q_pred == gold).float().mean()), "curves": {}, "nested": {}, "per_example": {}}
    for name, F in feats.items():
        Xs = {l: F[:, l].to(dev).float() for l in layers}
        accs = {}
        for l in layers:
            P, _ = cv_predict(Xs[l], Ygold, folds, score, strata=task); accs[l] = score(P, torch.arange(N, device=dev))
        P, chosen, _ = nested_predict(Xs, Ygold, folds, score, strata=task); p = rank_pred(P, torch.arange(N, device=dev))
        R["curves"][name] = [accs[l] for l in layers]; R["nested"][name] = {"acc": float((p == gold).float().mean()), "chosen": [(int(k), float(lm)) for k, lm in chosen]}
        R["per_example"][name] = p.cpu().tolist()
        print(f"{name:18s} by layer {[round(accs[l], 3) for l in layers]} | nested {R['nested'][name]['acc']:.3f} {chosen}", flush=True)
    # concatenation: audio-token mean + final-position (does question-free audio content add to what the final position has?)
    best_a = int(np.argmax(R["curves"]["audio_tokens_mean"])); best_f = int(np.argmax(R["curves"]["final_audio"]))
    Xcat = torch.cat([torch.nn.functional.normalize(feats["audio_tokens_mean"][:, layers[best_a]].to(dev).float(), dim=-1),
                      torch.nn.functional.normalize(feats["final_audio"][:, layers[best_f]].to(dev).float(), dim=-1)], 1)
    P, _ = cv_predict(Xcat, Ygold, folds, score, strata=task); R["concat_acc"] = score(P, torch.arange(N, device=dev)); R["concat_layers"] = [layers[best_a], layers[best_f]]
    print("concat audio_tokens_mean + final_audio:", R["concat_acc"], flush=True)
    # per sub-category / task tables at nested selection
    R["sub_table"] = {}; R["task_table"] = {}
    for key, arr, store in [("sub", sub, R["sub_table"]), ("task", task, R["task_table"])]:
        for s in sorted(set(arr)):
            m = torch.as_tensor(arr == s, device=dev); row = {"n": int(m.sum()), "chance": float((1.0 / MASK[m].sum(1).float()).mean()),
                "model": float(model_corr[m].float().mean()), "question_cosine": float((q_pred[m] == gold[m]).float().mean())}
            for name in feats: p = torch.tensor(R["per_example"][name], device=dev); row[name] = float((p[m] == gold[m]).float().mean())
            store[s] = row
    # nuisance closed-set probes from audio-token mean (one-hot ridge), per layer
    R["nuisance"] = {}
    for name, lab in [("task", task), ("dataset", dset)]:
        classes = sorted(set(lab)); y = torch.tensor([classes.index(x) for x in lab], device=dev); Y = torch.nn.functional.one_hot(y, len(classes)).float()
        sc = lambda P, idx: float((P.argmax(1) == y[idx]).float().mean()); accs = []
        for l in layers:
            P, _ = cv_predict(feats["audio_tokens_mean"][:, l].to(dev).float(), Y, folds, sc, strata=task); accs.append(sc(P, torch.arange(N, device=dev)))
        R["nuisance"][name] = {"classes": classes, "majority": float(collections.Counter(lab.tolist()).most_common(1)[0][1] / N), "acc_by_layer": accs}
        print(f"nuisance probe {name} ({len(classes)} classes, majority {R['nuisance'][name]['majority']:.3f}):", [round(a, 3) for a in accs], flush=True)
    R["meta_sub"] = sub.tolist(); R["meta_task"] = task.tolist(); R["gold"] = gold.cpu().tolist(); R["model_pred"] = model_pred.cpu().tolist(); R["layers"] = layers
    json.dump(R, open(args.out, "w")); print("saved", args.out)

if __name__ == "__main__":
    main()
