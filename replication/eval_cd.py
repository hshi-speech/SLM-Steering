"""Evaluate Design C outputs.
POPE: items = (clip, text, label). Baseline: yes iff margin_audio > 0. Calibrated baseline: yes iff margin_audio > tau (tau by CV).
CD: yes iff margin_audio - alpha*margin_silence > tau ((alpha, tau) by CV). 5-fold CV grouped by clip. Metrics: accuracy, F1,
yes-rate on distractors (hallucination), yes-rate on gold (recall). McNemar CD vs calibrated baseline.
GEN: hit rates of gold / distractor text per alpha, McNemar vs alpha=0."""
import json, sys, numpy as np, collections
from scipy.stats import binomtest
def mcnemar(a, b):
    n01 = int((a & ~b).sum()); n10 = int((~a & b).sum()); return n01, n10, (binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)
def pope(path):
    R = json.load(open(path)); ma = np.array([r["audio"] for r in R]); ms = np.array([r["silence"] for r in R]); y = np.array([r["label"] for r in R]); clip = np.array([r["i"] for r in R])
    print(f"POPE: {len(R)} items from {len(set(clip))} clips; top-1 is yes/no under audio in {np.mean([r['audio_top1_yesno'] for r in R]):.2f} of items")
    rng = np.random.default_rng(0); clips = np.array(sorted(set(clip))); rng.shuffle(clips); fold_of_clip = {c: k % 5 for k, c in enumerate(clips)}; fold = np.array([fold_of_clip[c] for c in clip])
    taus = np.linspace(-6, 6, 49); alphas = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    def metrics(pred):
        acc = float((pred == y).mean()); tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn); return {"acc": acc, "f1": f1, "yes_rate_distractor": float(pred[y == 0].mean()), "yes_rate_gold": float(pred[y == 1].mean())}
    base = ma > 0; out = {"baseline_thr0": metrics(base), "silence_thr0": metrics(ms > 0)}
    cal = np.zeros(len(y), bool); cd = np.zeros(len(y), bool); chosen = []
    for f in range(5):
        tr, te = fold != f, fold == f
        t_best = max(taus, key=lambda t: ((ma[tr] > t) == y[tr]).mean()); cal[te] = ma[te] > t_best
        best = max(((al, t) for al in alphas for t in taus), key=lambda p: (((ma[tr] - p[0] * ms[tr]) > p[1]) == y[tr]).mean()); cd[te] = (ma[te] - best[0] * ms[te]) > best[1]; chosen.append(best)
    out["calibrated_baseline_cv"] = metrics(cal); out["cd_cv"] = metrics(cd); out["cd_chosen"] = [(float(a), float(t)) for a, t in chosen]
    out["mcnemar_cd_vs_calibrated"] = mcnemar(cd == y, cal == y); out["mcnemar_cd_vs_baseline"] = mcnemar(cd == y, base == y); out["mcnemar_calibrated_vs_baseline"] = mcnemar(cal == y, base == y)
    # per-sub-category accuracy
    sub = np.array([r["sub"] for r in R]); out["by_sub"] = {s: {"n": int((sub == s).sum()), "base": float((base == y)[sub == s].mean()), "calib": float((cal == y)[sub == s].mean()), "cd": float((cd == y)[sub == s].mean())} for s in sorted(set(sub))}
    for k, v in out.items():
        if k != "by_sub": print(f"  {k}: {v}")
    for s, v in out["by_sub"].items(): print(f"    {s:35s} n={v['n']:3d} base {v['base']*100:.1f} calib {v['calib']*100:.1f} cd {v['cd']*100:.1f}")
    return out
def gen(path):
    R = json.load(open(path)); ks = list(R[0]["hit_gold"]); out = {}
    print(f"GEN: {len(R)} items; alphas {ks}")
    for k in ks:
        hg = np.array([r["hit_gold"][k] for r in R]); hd = np.array([r["hit_distractor"][k] for r in R]); ln = np.mean([len(r["outputs"][k].split()) for r in R])
        nonascii = float(np.mean([any(ord(ch) > 127 for ch in r["outputs"][k]) for r in R])); empty = float(np.mean([len(r["outputs"][k].strip()) == 0 for r in R]))
        out[k] = {"hit_gold": float(hg.mean()), "hit_distractor": float(hd.mean()), "mean_len_words": float(ln), "non_ascii_rate": nonascii, "empty_rate": empty, "mcnemar_vs_a0": mcnemar(hg, np.array([r["hit_gold"][ks[0]] for r in R]))}
        print(f"  alpha={k}: gold hit {hg.mean()*100:.1f}  distractor hit {hd.mean()*100:.1f}  mean len {ln:.1f} words  non-ASCII {nonascii*100:.1f}%  empty {empty*100:.1f}%  McNemar vs a=0 {out[k]['mcnemar_vs_a0']}")
    tasks = np.array([r["task"] for r in R]); out["by_task"] = {t: {k: float(np.mean([r["hit_gold"][k] for r in R if r["task"] == t])) for k in ks} for t in ["speech", "sound", "music"]}
    print("  by task:", out["by_task"]); out["examples"] = [{"q_i": r["i"], "gold": r["gold"], "outputs": r["outputs"]} for r in R[:8]]
    return out
if __name__ == "__main__":
    res = {}
    for p in sys.argv[1:]:
        res[p] = pope(p) if "pope" in p else gen(p)
    json.dump(res, open("results/eval_cd.json", "w"), default=float)
