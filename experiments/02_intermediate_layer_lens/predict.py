"""Section 4: label-free predictions. Reads a cache, writes results/pred_<set>.jsonl with NO gold field."""
import argparse, json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo.data import load_rows, items
from tfo.rule import window, analyse_row, decide_from_trajectory, ranks_per_layer

ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--set", required=True); ap.add_argument("--min_run", type=int, default=3)
args = ap.parse_args()
D = load_rows(args.cache); L = D["L"]; win = window(L); it = items()
ctrl_conds = [c for c in D["conds"] if c != "audio"]
out = open(f"results/pred_{args.set}.jsonl", "w"); n_trig = 0
for rm in D["rows"]:
    ri = rm["row"]; K = rm["K"]; x = D["lens"]["audio"][ri]
    A = analyse_row(x, K, win, min_run=args.min_run)
    rec = {k: rm[k] for k in ["row", "item", "r", "perm", "K", "task", "sub", "dataset", "audio_hash"]}
    rec.update({"a": A["a"], "b": A["b"], "main": A["main"], "main_triggered": A["main_triggered"],
                "reason": {"cnt_b": A["cnt_b"], "run_b": A["run_b"], "n_window": A["n_window"], "strict_majority_b": A["strict_majority_b"], "consecutive_b": A["consecutive_b"]},
                "majority_vote": A["majority_vote"], "consecutive_only": A["consecutive_only"], "majority_only": A["majority_only"],
                "margin_last": A["margin_last"], "rank_last": A["rank_last"], "counts_window": A["counts_window"],
                "top1_all_layers": {"audio": A["top1"]}, "gap_b_minus_a_window": {"audio": [A["gap_b_minus_a"][l] for l in win]},
                "content_a": it[rm["item"]]["choices"][rm["perm"][A["a"]]], "content_b": it[rm["item"]]["choices"][rm["perm"][A["b"]]]})
    for c in ctrl_conds:
        xc = D["lens"][c][ri]; order, _ = ranks_per_layer(xc, K); top1c = order[:, 0]
        ans, trig, cnt, run = decide_from_trajectory(top1c[win], A["a"], A["b"], min_run=args.min_run)
        rec[f"{c}_traj"] = ans; rec[f"{c}_traj_triggered"] = trig; rec[f"{c}_traj_reason"] = {"cnt_b": cnt, "run_b": run}
        rec["top1_all_layers"][c] = top1c.astype(int).tolist()
        xcf = np.asarray(xc, dtype=np.float64); rec["gap_b_minus_a_window"][c] = (xcf[win, A["b"]] - xcf[win, A["a"]]).tolist()
    assert "gold" not in rec and "gold_pos" not in rec
    out.write(json.dumps(rec) + "\n"); n_trig += A["main_triggered"]
out.close()
print(f"{args.set}: {len(D['rows'])} rows, main rule triggered on {n_trig} ({100*n_trig/len(D['rows']):.2f}%), window layers {win[0]+1}..{win[-1]+1} of {L}, controls {ctrl_conds}")
