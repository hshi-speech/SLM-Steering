"""Figures for the Step-1 analysis (robust to missing result files)."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ORIG = [("Qwen2-Audio-7B-Instruct","q2a_instruct"),("R1-AQA","r1aqa"),("Qwen2.5-Omni-7B","qwen25omni"),("Qwen2.5-Omni-3B","omni3b"),("Voxtral-Mini-3B","voxtral")]
def J(p):
    return json.load(open(p)) if os.path.exists(p) else None
CS = {n: J(f"results/calib_steer_{t}.json") for n, t in ORIG}; AN = {n: J(f"results/analysis_{t}.json") for n, t in ORIG}
# F1 steering curves raw vs calibrated
fig, axes = plt.subplots(1, 5, figsize=(20, 3.8), sharey=False)
for ax, (n, t) in zip(axes, ORIG):
    c = CS[n]
    if c is None: ax.set_title(n + " (missing)"); continue
    b0, cb0 = c["baseline"]["acc"] * 100, c["baseline"]["calibrated_acc"] * 100
    for name, col in [("last_layer", "C0"), ("specialist_raw", "C1")]:
        rows = c["steer"][name]["rows"]; x = [r["beta"] for r in rows]
        ax.plot(x, [r["acc"] * 100 for r in rows], "-o", color=col, ms=3, label=f"{name} raw")
        ax.plot(x, [r["calibrated_acc"] * 100 for r in rows], "--s", color=col, ms=3, label=f"{name} calibrated")
    ax.axhline(b0, color="k", lw=1, label="baseline"); ax.axhline(cb0, color="k", lw=1, ls="--", label="calibrated baseline")
    ax.set_xscale("log"); ax.set_xlabel("β"); ax.set_title(n, fontsize=10); ax.grid(alpha=.3)
axes[0].set_ylabel("MMAU test-mini acc (%)"); axes[-1].legend(fontsize=7, loc="lower left")
plt.tight_layout(); plt.savefig("results/figs/f1_steer_raw_vs_calibrated.png", dpi=140); plt.close()
# F2 letter histograms: gold vs audio vs silence vs steered (best raw specialist beta), Qwen2-Audio original and rotated
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
for ax, tag, title in [(axes[0], "q2a_instruct", "Qwen2-Audio, original option order"), (axes[1], "q2a_instruct_rot", "Qwen2-Audio, options rotated (uniform gold)")]:
    c = J(f"results/calib_steer_{tag}.json"); d = J(f"results/audit_delta_{tag}.json") or J(f"results/audit_delta_{'q2a_rot' if tag.endswith('rot') else tag}.json")
    if c is None or d is None: ax.set_title(title + " (missing)"); continue
    ld = d["letter_dist"]; best = c["steer"]["specialist_raw"]["best_raw"]
    # steered distribution: from audit_delta last-layer steering at beta=2 as proxy if not stored
    st = d["steer_last_layer"]["2"]["pred_dist"]
    xs = np.arange(4); w = 0.2
    for i, (lab, v) in enumerate([("gold", ld["gold"]), ("pred: audio", ld["pred_audio"]), ("pred: silence", ld["pred_silence"]), ("pred: steered β=2 (last layer)", st)]):
        ax.bar(xs + (i - 1.5) * w, v[:4], w, label=lab)
    ax.set_xticks(xs); ax.set_xticklabels(list("ABCD")); ax.set_title(title, fontsize=10); ax.set_ylabel("count"); ax.grid(axis="y", alpha=.3)
axes[0].legend(fontsize=7); plt.tight_layout(); plt.savefig("results/figs/f2_letter_histograms.png", dpi=140); plt.close()
# F3 rotation: baseline and paper-method CV gain, original vs rotated
names, b_o, b_r, g_o, g_r, s_o, s_r = [], [], [], [], [], [], []
for n, t in ORIG:
    ao, ar = AN[n], J(f"results/analysis_{t}_rot.json")
    if ao is None or ar is None: continue
    key = "K=20/steer/raw/silence"
    names.append(n); b_o.append(ao["baseline"]["acc"] * 100); b_r.append(ar["baseline"]["acc"] * 100)
    s_o.append(ao["silence_only"]["acc"] * 100); s_r.append(ar["silence_only"]["acc"] * 100)
    g_o.append((ao["specialist"][key]["cv_acc"] - ao["baseline"]["acc"]) * 100); g_r.append((ar["specialist"][key]["cv_acc"] - ar["baseline"]["acc"]) * 100)
if names:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6)); xs = np.arange(len(names)); w = 0.35
    axes[0].bar(xs - w/2, b_o, w, label="original order"); axes[0].bar(xs + w/2, b_r, w, label="rotated (uniform gold)")
    axes[0].set_xticks(xs); axes[0].set_xticklabels(names, rotation=20, fontsize=8); axes[0].set_ylabel("baseline acc (%)"); axes[0].legend(fontsize=8); axes[0].set_ylim(55, 80); axes[0].grid(axis="y", alpha=.3)
    axes[1].bar(xs - w/2, g_o, w, label="original order"); axes[1].bar(xs + w/2, g_r, w, label="rotated"); axes[1].axhline(0, color="k", lw=1)
    axes[1].set_xticks(xs); axes[1].set_xticklabels(names, rotation=20, fontsize=8); axes[1].set_ylabel("paper method (K=20, CV) gain, pp"); axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig("results/figs/f3_rotation_control.png", dpi=140); plt.close()
# F4 delta variance decomposition by layer
fig, axes = plt.subplots(1, 5, figsize=(20, 3.5), sharey=True)
for ax, (n, t) in zip(axes, ORIG):
    d = J(f"results/audit_delta_{t}.json")
    if d is None: continue
    L = len(d["r2"]["task"]); x = np.arange(1, L + 1)
    for k, lab in [("dataset", "source dataset id"), ("task", "task domain"), ("logdur", "log duration"), ("gold", "gold letter"), ("pred_change", "predicted-letter change")]:
        ax.plot(x, np.array(d["r2"][k]) * 100, label=lab)
    ax.plot(x, np.array(d["pc1_frac"]) * 100, "k:", label="PC1 share")
    ax.set_title(n, fontsize=10); ax.set_xlabel("layer"); ax.grid(alpha=.3)
axes[0].set_ylabel("% of audio−silence delta variance"); axes[-1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("results/figs/f4_delta_variance.png", dpi=140); plt.close()
# F5 scatter: A-deficit vs paper-method CV gain, over all caches
pts = []
for f in sorted(os.listdir("results")):
    if not (f.startswith("analysis_") and f.endswith(".json")) or "smoke" in f: continue
    tag = f[len("analysis_"):-5]; a = J("results/" + f); c = J(f"results/calib_steer_{tag}.json")
    if a is None or c is None or "specialist" not in a: continue
    key = "K=20/steer/raw/silence"
    if key not in a["specialist"]: continue
    calgain = (c["baseline"]["calibrated_acc"] - c["baseline"]["acc"]) * 100   # how much a letter-prior fix alone is worth
    gain = (a["specialist"][key]["cv_acc"] - a["baseline"]["acc"]) * 100
    pts.append((tag, calgain, gain, (c["baseline"]["goldA"] - c["baseline"]["predA"]) / c["N"] * 100))
if pts:
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for tag, x, y, cal in pts:
        ax.scatter(x, y, s=40, color="C1" if "rot" in tag else ("C2" if "_P" in tag else "C0")); ax.annotate(tag, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    xs = np.array([p[1] for p in pts]); ys = np.array([p[2] for p in pts])
    if len(pts) > 2:
        b = np.polyfit(xs, ys, 1); r = np.corrcoef(xs, ys)[0, 1]; xx = np.linspace(xs.min(), xs.max(), 10); ax.plot(xx, np.polyval(b, xx), "k--", lw=1, label=f"r = {r:.2f}")
        ax.legend(fontsize=8)
    ax.axhline(0, color="k", lw=.8); ax.set_xlabel("letter-prior headroom: calibrated baseline − baseline, pp"); ax.set_ylabel("paper method (K=20, CV) gain over baseline, pp"); ax.grid(alpha=.3)
    ax.set_title("Paper-method gain vs. what a letter-prior fix alone gives (blue original, orange rotated, green prompt variants)", fontsize=8)
    plt.tight_layout(); plt.savefig("results/figs/f5_deficit_vs_gain.png", dpi=140); plt.close()
    json.dump(pts, open("results/figs/f5_points.json", "w"))
print("figures written:", sorted(os.listdir("results/figs")))
