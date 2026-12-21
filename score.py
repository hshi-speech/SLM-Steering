"""Section 5: score label-free predictions against gold. results/score_<set>.json"""
import argparse, json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo.data import items
from tfo.stats import mcnemar_exact, cluster_bootstrap_diff, cluster_bootstrap_mean

ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--n_boot", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--comparators", default=None, help="old-round tag for analysis_/calib_steer_ json (screening sets only)")
args = ap.parse_args()
P = [json.loads(l) for l in open(f"results/pred_{args.set}.jsonl")]; it = items(); R = len(P)
for p in P: p["gold_pos"] = p["perm"].index(it[p["item"]]["gold_orig"])
gold = np.array([p["gold_pos"] for p in P]); a = np.array([p["a"] for p in P]); b = np.array([p["b"] for p in P])
item_of = np.array([p["item"] for p in P]); clus = np.array([p["audio_hash"] for p in P]); task = np.array([p["task"] for p in P]); rot = np.array([p["r"] for p in P])
margin = np.array([p["margin_last"] for p in P])
methods = {"native": a, "main": np.array([p["main"] for p in P]), "majority_vote": np.array([p["majority_vote"] for p in P]),
           "consecutive_only": np.array([p["consecutive_only"] for p in P]), "majority_only": np.array([p["majority_only"] for p in P])}
for c in ["silence", "mismatch", "noise", "reverse"]:
    if f"{c}_traj" in P[0]: methods[f"{c}_traj"] = np.array([p[f"{c}_traj"] for p in P])
n_trig = int((methods["main"] != a).sum())
# equal-trigger controls (offline)
m_margin = a.copy(); idx = np.argsort(margin, kind="stable")[:n_trig]; m_margin[idx] = b[idx]; methods["equal_trigger_margin"] = m_margin
rng = np.random.default_rng(args.seed); rand_accs = []; rand_net = []
for _ in range(100):
    m = a.copy(); idx = rng.choice(R, n_trig, replace=False); m[idx] = b[idx]
    cor = (m == gold); rand_accs.append(cor.mean()); rand_net.append(int(((m != a) & cor).sum()) - int(((m != a) & (a == gold)).sum()))
items_u = np.unique(item_of); inv = np.searchsorted(items_u, item_of)
def per_item(correct_rows):  # mean over an item's rotations
    s = np.bincount(inv, weights=correct_rows.astype(float), minlength=len(items_u)); n = np.bincount(inv, minlength=len(items_u)); return s / n
clus_item = np.array([it[i]["audio_hash"] for i in items_u]); task_item = np.array([it[i]["task"] for i in items_u])
base_rows = (a == gold); base_item = per_item(base_rows)
out = {"set": args.set, "rows": R, "items": int(len(items_u)), "unique_clips": int(len(np.unique(clus))), "n_trig_main": n_trig, "methods": {}}
for name, pred in methods.items():
    cor = (pred == gold); flip = pred != a
    wr = int((flip & cor).sum()); rw = int((flip & base_rows).sum()); ww = int((flip & ~cor & ~base_rows).sum())
    pi = per_item(cor); acc = float(pi.mean() * 100)
    d, lo, hi, _ = cluster_bootstrap_diff(base_item, pi, clus_item, n_boot=args.n_boot, seed=args.seed) if name != "native" else (0.0, 0.0, 0.0, None)
    rec = {"acc": acc, "delta_pp": float(d * 100), "ci95": [float(lo * 100), float(hi * 100)], "trigger_rate": float(flip.mean() * 100), "n_flip": int(flip.sum()),
           "wrong_to_right": wr, "right_to_wrong": rw, "wrong_to_wrong": ww, "net": wr - rw, "precision_per_flip": (wr / flip.sum() if flip.sum() else None),
           "by_task": {t: float(pi[task_item == t].mean() * 100) for t in ["speech", "sound", "music"]},
           "by_rotation": {int(r): {"acc": float(cor[rot == r].mean() * 100), "n": int((rot == r).sum()),
                                    "mcnemar_p": mcnemar_exact(int((base_rows & ~cor & (rot == r)).sum()), int((~base_rows & cor & (rot == r)).sum())),
                                    "native_only": int((base_rows & ~cor & (rot == r)).sum()), "method_only": int((~base_rows & cor & (rot == r)).sum())} for r in np.unique(rot)}}
    out["methods"][name] = rec
out["methods"]["equal_trigger_random"] = {"acc_mean": float(np.mean(rand_accs) * 100), "acc_sd": float(np.std(rand_accs) * 100), "net_mean": float(np.mean(rand_net)), "net_sd": float(np.std(rand_net)), "n_flip": n_trig, "reps": 100}
# main vs key controls (paired cluster bootstrap)
pi_main = per_item(methods["main"] == gold); out["main_vs"] = {}
for name in ["majority_vote", "consecutive_only", "majority_only", "silence_traj", "mismatch_traj", "equal_trigger_margin", "noise_traj"]:
    if name in methods:
        d, lo, hi, _ = cluster_bootstrap_diff(per_item(methods[name] == gold), pi_main, clus_item, n_boot=args.n_boot, seed=args.seed + 1)
        out["main_vs"][name] = {"delta_pp": float(d * 100), "ci95": [float(lo * 100), float(hi * 100)]}
# consistency across rotations (items with >1 row)
multi = np.bincount(inv, minlength=len(items_u)) > 1; out["consistency"] = {"items_with_multiple_rotations": int(multi.sum())}
if multi.any():
    for name in ["native", "main"]:
        pred = methods[name]; content = np.array([p["perm"][int(pred[k])] for k, p in enumerate(P)])
        same_content = []; same_letter = []; vote_correct = []
        for ii in np.flatnonzero(multi):
            rows = np.flatnonzero(inv == ii)
            same_content.append(len(set(content[rows])) == 1); same_letter.append(len(set(pred[rows])) == 1)
            cnt = collections.Counter(content[rows].tolist()); top = max(cnt.values()); cands = [c for c, v in cnt.items() if v == top]
            if len(cands) == 1: voted = cands[0]
            else:  # tie: the candidate with the largest last-layer margin among its rows
                best = None
                for rr in rows:
                    if content[rr] in cands:
                        mg = margin[rr] if pred[rr] == a[rr] else -margin[rr]
                        if best is None or mg > best[0]: best = (mg, content[rr])
                voted = best[1]
            vote_correct.append(voted == it[items_u[ii]]["gold_orig"])
        out["consistency"][name] = {"same_content_all_rotations": float(np.mean(same_content) * 100), "same_letter_all_rotations": float(np.mean(same_letter) * 100),
                                    "vote_over_rotations_acc": float(np.mean(vote_correct) * 100), "note": "vote uses K forward passes; not a single-pass method"}
# gold letter / predicted letter histograms
out["hist"] = {"gold_pos": np.bincount(gold, minlength=8).tolist(), "native_pos": np.bincount(a, minlength=8).tolist(), "main_pos": np.bincount(methods["main"], minlength=8).tolist()}
out["overhead"] = {"native": "1 forward", "main": "1 forward + per-layer norm/lm_head readout of 8 letter rows at one position (<< 0.1% of a forward)", "silence_traj / mismatch_traj": "2 forwards (diagnostic controls)"}
if args.comparators:
    try:
        A = json.load(open(f"/home/zixiongsu/steering/results/analysis_{args.comparators}.json")); C = json.load(open(f"/home/zixiongsu/steering/results/calib_steer_{args.comparators}.json"))
        sp = A["specialist"]["K=20/steer/raw/silence"]; cd = A["contrastive_decoding"]["silence"]
        out["previous_round"] = {
            "baseline_acc": A["baseline"]["acc"] * 100,
            "specialist_steering_K20_cv": {"acc": sp["cv_acc"] * 100, "mcnemar_p": sp["mcnemar_p"], "random_heads_cv_mean": sp["random_cv_mean"] * 100, "labels": "heads and beta chosen by 5-fold CV on MMAU labels", "forwards": 2},
            "logit_contrastive_decoding_cv": {"acc": cd["cv_acc"] * 100, "mcnemar_p": cd["mcnemar_p"], "labels": "alpha chosen by 5-fold CV on MMAU labels", "forwards": 2},
            "supervised_letter_calibration": {"acc": C["baseline"]["calibrated_acc"] * 100, "labels": "8-parameter ridge on letter logits, nested CV; SUPERVISED, not training-free", "forwards": 1}}
    except Exception as e: out["previous_round"] = {"error": str(e)}
json.dump(out, open(f"results/score_{args.set}.json", "w"), indent=1)
m = out["methods"]
print(f"{args.set}: native {m['native']['acc']:.2f} | main {m['main']['acc']:.2f} (Δ {m['main']['delta_pp']:+.2f} CI [{m['main']['ci95'][0]:+.2f},{m['main']['ci95'][1]:+.2f}]; trig {m['main']['n_flip']}, w→r {m['main']['wrong_to_right']}, r→w {m['main']['right_to_wrong']}, w→w {m['main']['wrong_to_wrong']}) | "
      f"majvote {m['majority_vote']['delta_pp']:+.2f} | consec {m['consecutive_only']['delta_pp']:+.2f} | major {m['majority_only']['delta_pp']:+.2f} | "
      + " | ".join(f"{k} {m[k]['delta_pp']:+.2f}" for k in m if k.endswith("_traj")) + f" | eq-margin {m['equal_trigger_margin']['delta_pp']:+.2f} | eq-random {m['equal_trigger_random']['acc_mean']-m['native']['acc']:+.2f}±{m['equal_trigger_random']['acc_sd']:.2f}")
