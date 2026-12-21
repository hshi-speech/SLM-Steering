"""Section 3 diagnostics (post hoc, use gold). Input: results/pred_<set>.jsonl (+ items.json). Output: results/diag_<set>.json"""
import argparse, json, os, sys, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo.data import items
from tfo.rule import window, max_run, support_stats
from tfo.stats import cluster_bootstrap_diff, cluster_bootstrap_mean

ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--n_perm", type=int, default=1000); ap.add_argument("--n_boot", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
P = [json.loads(l) for l in open(f"results/pred_{args.set}.jsonl")]; it = items(); R = len(P)
L = len(P[0]["top1_all_layers"]["audio"]); win = window(L); conds = list(P[0]["top1_all_layers"].keys()); ctrls = [c for c in conds if c != "audio"]
for p in P: p["gold_pos"] = p["perm"].index(it[p["item"]]["gold_orig"])
gold = np.array([p["gold_pos"] for p in P]); a = np.array([p["a"] for p in P]); b = np.array([p["b"] for p in P]); K = np.array([p["K"] for p in P])
clus = np.array([p["audio_hash"] for p in P]); task = np.array([p["task"] for p in P]); rot = np.array([p["r"] for p in P])
T = {c: np.array([p["top1_all_layers"][c] for p in P]) for c in conds}              # (R, L)
TW = {c: T[c][:, win] for c in conds}
GAP = {c: np.array([p["gap_b_minus_a_window"][c] for p in P]) for c in conds}       # (R, nW) b - a logit gap
wrong = a != gold; correct = ~wrong
rank_last = np.array([p["rank_last"] for p in P], dtype=object)
gold_rank_last = np.array([p["rank_last"][p["gold_pos"]] for p in P])             # 0 = first
out = {"set": args.set, "rows": R, "L": L, "window_1idx": [int(win[0] + 1), int(win[-1] + 1)], "n_window": int(len(win)), "conds": conds,
       "n_wrong": int(wrong.sum()), "n_correct": int(correct.sum())}
# 1. coverage: gold rank at the last layer among wrong rows
cnt = collections.Counter(gold_rank_last[wrong].tolist())
out["coverage"] = {"gold_rank_among_wrong": {f"rank{k+1}": int(cnt.get(k, 0)) for k in range(1, 8) if cnt.get(k, 0)},
                   "gold_is_b_frac_of_wrong": float((gold_rank_last[wrong] == 1).mean()), "upper_bound_acc_if_all_b_fixed": float(((a == gold) | (gold == b)).mean() * 100)}
def supp(TWc, cand):
    """per-row support stats of candidate array cand in window trajectory TWc (R, nW)."""
    hit = TWc == cand[:, None]; frac = hit.mean(1); cntw = hit.sum(1); n = hit.shape[1]
    run = np.array([max_run(h) for h in hit])
    return {"any": cntw > 0, "run3": run >= 3, "strict_majority": cntw * 2 > n, "stable": (cntw * 2 > n) & (run >= 3), "frac": frac, "run": run}
# 2. gold support in W among wrong rows; wrong-candidate support among correct rows
S_gold = {c: supp(TW[c], gold) for c in conds}; S_b = {c: supp(TW[c], b) for c in conds}
def rates(S, mask): return {k: float(S[k][mask].mean() * 100) for k in ["any", "run3", "strict_majority", "stable"]} | {"mean_frac": float(S["frac"][mask].mean() * 100)}
out["gold_support_wrong_rows"] = {c: rates(S_gold[c], wrong) for c in conds}
out["gold_support_all_rows"] = {c: rates(S_gold[c], np.ones(R, bool)) for c in conds}
out["gold_support_correct_rows"] = {c: rates(S_gold[c], correct) for c in conds}
out["b_support_correct_rows"] = {c: rates(S_b[c], correct) for c in conds}        # false support for the strongest wrong candidate
# any wrong candidate with >=3 consecutive / strict majority among correct rows (audio)
anyw_run3 = np.zeros(R, bool); anyw_major = np.zeros(R, bool)
for i in range(R):
    for c in range(K[i]):
        if c == a[i]: continue
        h = TW["audio"][i] == c
        if max_run(h) >= 3: anyw_run3[i] = True
        if h.sum() * 2 > len(h): anyw_major[i] = True
out["any_wrong_candidate_support_correct_rows_audio"] = {"run3": float(anyw_run3[correct].mean() * 100), "strict_majority": float(anyw_major[correct].mean() * 100)}
# 3. audio vs controls: support for b (a, b fixed from real audio) in three groups
groups = {"b_correct": gold == b, "a_correct": gold == a, "both_wrong": (gold != a) & (gold != b)}
out["b_support_by_group"] = {}
for gname, gm in groups.items():
    rec = {"n": int(gm.sum())}
    for c in conds:
        rec[c] = {"win_share": float(S_b[c]["frac"][gm].mean() * 100), "stable_rate": float(S_b[c]["stable"][gm].mean() * 100), "run3_rate": float(S_b[c]["run3"][gm].mean() * 100),
                  "mean_gap_b_minus_a": float(GAP[c][gm].mean())}
    for c in ctrls:
        d, lo, hi, _ = cluster_bootstrap_diff(S_b[c]["frac"][gm], S_b["audio"]["frac"][gm], clus[gm], n_boot=args.n_boot, seed=args.seed)
        d2, lo2, hi2, _ = cluster_bootstrap_diff(S_b[c]["stable"][gm].astype(float), S_b["audio"]["stable"][gm].astype(float), clus[gm], n_boot=args.n_boot, seed=args.seed)
        rec[f"audio_minus_{c}"] = {"win_share_pp": [float(d * 100), float(lo * 100), float(hi * 100)], "stable_rate_pp": [float(d2 * 100), float(lo2 * 100), float(hi2 * 100)]}
    out["b_support_by_group"][gname] = rec
# full-row gold support: audio vs controls (all rows, and wrong rows)
out["gold_support_audio_minus_ctrl"] = {}
for c in ctrls:
    for mname, mm in [("all", np.ones(R, bool)), ("wrong", wrong)]:
        d, lo, hi, _ = cluster_bootstrap_diff(S_gold[c]["stable"][mm].astype(float), S_gold["audio"]["stable"][mm].astype(float), clus[mm], n_boot=args.n_boot, seed=args.seed)
        d2, lo2, hi2, _ = cluster_bootstrap_diff(S_gold[c]["frac"][mm], S_gold["audio"]["frac"][mm], clus[mm], n_boot=args.n_boot, seed=args.seed)
        out["gold_support_audio_minus_ctrl"][f"{c}/{mname}"] = {"stable_rate_pp": [float(d * 100), float(lo * 100), float(hi * 100)], "win_share_pp": [float(d2 * 100), float(lo2 * 100), float(hi2 * 100)]}
# 4. per-layer curves (audio and controls): P(gold rank-1 at layer l | wrong), P(gold rank-1 | correct), P(b rank-1 | wrong), P(b rank-1 | correct), P(a rank-1)
out["layer_curves"] = {}
for c in conds:
    out["layer_curves"][c] = {"gold_top1_wrong": (T[c][wrong] == gold[wrong, None]).mean(0).tolist(), "gold_top1_correct": (T[c][correct] == gold[correct, None]).mean(0).tolist(),
                              "b_top1_wrong": (T[c][wrong] == b[wrong, None]).mean(0).tolist(), "b_top1_correct": (T[c][correct] == b[correct, None]).mean(0).tolist(),
                              "a_top1_all": (T[c] == a[:, None]).mean(0).tolist()}
# 5. letter-swap / content consistency across rotations (formal sets): does stable support follow the content or the letter?
item_of = np.array([p["item"] for p in P]); out["cross_rotation"] = None
by_item = collections.defaultdict(list)
for i in range(R): by_item[item_of[i]].append(i)
multi = [v for v in by_item.values() if len(v) > 1]
if multi:
    follow_content = []; follow_letter = []; n_pairs = 0
    for rows in multi:
        for i in rows:
            if not S_b["audio"]["stable"][i]: continue
            cont_b = P[i]["perm"][b[i]]; letter_b = b[i]
            for j in rows:
                if j == i: continue
                n_pairs += 1
                pos_c = P[j]["perm"].index(cont_b)                      # where the same content sits in rotation j
                hc = TW["audio"][j] == pos_c; hl = TW["audio"][j] == letter_b
                follow_content.append(bool((hc.sum() * 2 > len(hc)) and max_run(hc) >= 3)); follow_letter.append(bool((hl.sum() * 2 > len(hl)) and max_run(hl) >= 3))
    out["cross_rotation"] = {"stable_b_rows": int(S_b["audio"]["stable"].sum()), "pairs": n_pairs, "same_content_stable_in_other_rotation": float(np.mean(follow_content) * 100) if n_pairs else None,
                             "same_letter_stable_in_other_rotation": float(np.mean(follow_letter) * 100) if n_pairs else None}
# 6. permutation test: shuffle gold letters within (rotation, domain, a) groups of wrong rows; statistic = stable/run3/any gold-support rate on the audio trajectory
rng = np.random.default_rng(args.seed); widx = np.flatnonzero(wrong)
keys = [(int(rot[i]), task[i], int(a[i])) for i in widx]; grp = collections.defaultdict(list)
for k, i in zip(keys, widx): grp[k].append(i)
eff, ineff = [], []
for k, v in grp.items():
    g = gold[v]
    (eff if (len(v) >= 2 and len(set(g.tolist())) > 1) else ineff).append(k)
def stat_rates(g):
    h = TW["audio"][widx] == g[:, None]; cntw = h.sum(1); n = h.shape[1]; run = np.array([max_run(x) for x in h])
    return np.array([(cntw > 0).mean(), (run >= 3).mean(), ((cntw * 2 > n) & (run >= 3)).mean()])
real = stat_rates(gold[widx]); perm_stats = np.zeros((args.n_perm, 3)); gperm = gold.copy()
for t in range(args.n_perm):
    for k in eff:
        v = grp[k]; gperm[v] = gold[v][rng.permutation(len(v))]
    perm_stats[t] = stat_rates(gperm[widx])
out["permutation_test"] = {"groups": len(grp), "effective_groups": len(eff), "ineffective_groups": len(ineff), "rows_in_ineffective_groups": int(sum(len(grp[k]) for k in ineff)),
                           "ineffective_examples": [list(map(str, k)) for k in ineff[:10]],
                           "real": {"any": float(real[0] * 100), "run3": float(real[1] * 100), "stable": float(real[2] * 100)},
                           "shuffled_mean": {"any": float(perm_stats[:, 0].mean() * 100), "run3": float(perm_stats[:, 1].mean() * 100), "stable": float(perm_stats[:, 2].mean() * 100)},
                           "shuffled_sd": {"any": float(perm_stats[:, 0].std() * 100), "run3": float(perm_stats[:, 1].std() * 100), "stable": float(perm_stats[:, 2].std() * 100)},
                           "p_real_ge_shuffled": {"any": float(((perm_stats[:, 0] >= real[0]).sum() + 1) / (args.n_perm + 1)), "run3": float(((perm_stats[:, 1] >= real[1]).sum() + 1) / (args.n_perm + 1)), "stable": float(((perm_stats[:, 2] >= real[2]).sum() + 1) / (args.n_perm + 1))},
                           "note": "shuffled gold keeps each row's full layer trajectory, the group's letter distribution and the final letter a; it does not control item difficulty"}
# 7. examples: successes (wrong->right) and failures (right->wrong) of the main rule
main = np.array([p["main"] for p in P]); ex = {"success": [], "failure": [], "wrong_to_wrong": []}
for i in range(R):
    if main[i] == a[i]: continue
    kind = "success" if main[i] == gold[i] else ("failure" if a[i] == gold[i] else "wrong_to_wrong")
    if len(ex[kind]) < 6:
        p = P[i]; m = it[p["item"]]
        ex[kind].append({"row": i, "item": p["item"], "r": p["r"], "task": p["task"], "sub": p["sub"], "question": m["question"][:160], "a": "ABCDEFGH"[a[i]], "b": "ABCDEFGH"[b[i]], "gold": "ABCDEFGH"[gold[i]],
                         "content_a": p["content_a"], "content_b": p["content_b"], "content_gold": m["choices"][m["gold_orig"]], "top1_audio": "".join("ABCDEFGH"[t] for t in T["audio"][i]),
                         "top1_silence": "".join("ABCDEFGH"[t] for t in T["silence"][i]) if "silence" in T else None, "top1_mismatch": "".join("ABCDEFGH"[t] for t in T["mismatch"][i]) if "mismatch" in T else None,
                         "margin_last": p["margin_last"], "cnt_b": p["reason"]["cnt_b"], "run_b": p["reason"]["run_b"]})
out["examples"] = ex
# by-task breakdown of gold support in wrong rows and of trigger precision
out["by_task"] = {}
for t in ["speech", "sound", "music"]:
    m = wrong & (task == t); flips = (main != a) & (task == t)
    out["by_task"][t] = {"n_wrong": int(m.sum()), "gold_stable_support_wrong_audio": float(S_gold["audio"]["stable"][m].mean() * 100), "gold_is_b_frac": float((gold_rank_last[m] == 1).mean()) if m.any() else None,
                         "flips": int(flips.sum()), "flips_wrong_to_right": int((flips & (main == gold)).sum()), "flips_right_to_wrong": int((flips & (a == gold)).sum())}
json.dump(out, open(f"results/diag_{args.set}.json", "w"), indent=1)
g = out["gold_support_wrong_rows"]["audio"]; cb = out["b_support_correct_rows"]["audio"]; pt = out["permutation_test"]
print(f"{args.set}: wrong {out['n_wrong']} | gold=b {out['coverage']['gold_is_b_frac_of_wrong']*100:.1f}% (UB acc {out['coverage']['upper_bound_acc_if_all_b_fixed']:.1f}) | gold in W (wrong rows): any {g['any']:.1f} run3 {g['run3']:.1f} major {g['strict_majority']:.1f} stable {g['stable']:.1f} | "
      f"b support on correct rows: run3 {cb['run3']:.1f} major {cb['strict_majority']:.1f} stable {cb['stable']:.1f} | perm test stable real {pt['real']['stable']:.2f} vs shuffled {pt['shuffled_mean']['stable']:.2f}±{pt['shuffled_sd']['stable']:.2f} p={pt['p_real_ge_shuffled']['stable']:.3f} (ineffective groups {pt['ineffective_groups']}, rows {pt['rows_in_ineffective_groups']})")
for gname, rec in out["b_support_by_group"].items():
    s = f"   {gname} n={rec['n']}: " + " | ".join(f"{c} share {rec[c]['win_share']:.1f} stable {rec[c]['stable_rate']:.1f}" for c in conds)
    s += " | " + " ".join(f"aud−{c} share {rec[f'audio_minus_{c}']['win_share_pp'][0]:+.1f}[{rec[f'audio_minus_{c}']['win_share_pp'][1]:+.1f},{rec[f'audio_minus_{c}']['win_share_pp'][2]:+.1f}]" for c in ctrls)
    print(s)
