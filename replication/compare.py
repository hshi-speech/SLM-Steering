"""Cross-model summary table from results/analysis*.json."""
import json, glob, sys, os

def pct(x): return f"{x*100:.1f}"

def main(files):
    rows = []
    for f in files:
        R = json.load(open(f))
        name = os.path.basename(f).replace("analysis_", "").replace("analysis", "omni7b").replace(".json", "")
        st, sp = R["steering"], R.get("specialist", {})
        cd = {r: R["contrastive_decoding"][r]["cv_acc"] for r in R["contrastive_decoding"]}
        best_cd = max(cd, key=cd.get)
        def best(prefix):
            ks = [k for k in st if k.startswith(prefix)]
            k = max(ks, key=lambda k: st[k]["cv_acc"]); return k, st[k]
        k_sl, sl = best("single_layer/")
        k_ll, ll = best("last_layer/")
        k_au, au = best("all_uniform/")
        spk = [k for k in sp if k.startswith("K=20/steer/")]
        k_sp = max(spk, key=lambda k: sp[k]["cv_acc"]) if spk else None
        rows.append({
            "model": name, "N": R["N"],
            "baseline": pct(R["baseline"]["acc"]), "by_task": R["baseline"]["by_task"],
            "silence_only": pct(R["silence_only"]["acc"]), "flip_rate": pct(R["flip_vs_silence"]["flip_rate"]),
            "CD_best": f"{pct(cd[best_cd])} ({best_cd})",
            "paper_K20_silence_raw": f"{pct(sp['K=20/steer/raw/silence']['cv_acc'])} (rand {pct(sp['K=20/steer/raw/silence']['random_cv_mean'])}±{pct(sp['K=20/steer/raw/silence']['random_cv_std'])}, p={sp['K=20/steer/raw/silence']['mcnemar_p']:.2g})" if "K=20/steer/raw/silence" in sp else "-",
            "paper_K20_best": f"{pct(sp[k_sp]['cv_acc'])} ({k_sp.split('steer/')[1]}, p={sp[k_sp]['mcnemar_p']:.2g})" if k_sp else "-",
            "single_layer_best": f"{pct(sl['cv_acc'])} ({k_sl.split('/',1)[1]}; oracle {pct(sl['oracle_acc'])} @ {sl['oracle_setting']}, p={sl['mcnemar_p']:.2g})",
            "last_layer_best": f"{pct(ll['cv_acc'])} ({k_ll.split('/',1)[1]}, p={ll['mcnemar_p']:.2g})",
            "all_uniform_best": f"{pct(au['cv_acc'])} ({k_au.split('/',1)[1]}, p={au['mcnemar_p']:.2g})",
            "listening_auc_K20": f"{sp['K=20/listening']['auc']:.3f} (rand {sp['K=20/listening']['random_auc_mean']:.3f}±{sp['K=20/listening']['random_auc_std']:.3f}; flip-test p={sp['K=20/listening'].get('mw_p', float('nan')):.2g})" if "K=20/listening" in sp else "-",
            "top_heads": [(h["layer"], h["head"], h["rho"]) for h in R.get("specialist_heads_all_data_top30", [])[:5]],
        })
    for r in rows:
        print(f"\n### {r['model']}  (N={r['N']})")
        for k, v in r.items():
            if k in ("model", "N"): continue
            print(f"  {k:24s} {v}")

if __name__ == "__main__":
    files = sys.argv[1:] or sorted(glob.glob("/home/zixiongsu/steering/results/analysis*.json"))
    files = [f for f in files if "smoke" not in f]
    main(files)
