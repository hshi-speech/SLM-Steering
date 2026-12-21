"""Figures for TFO-02 (skips a figure when its results are missing)."""
import sys, os, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo2.common import CFG, ROOT, CELLS
plt.rcParams.update({"font.family": ["Noto Sans CJK SC", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#bbbbbb", "axes.titlesize": 11})
COND = {"audio": "#257de0", "silence": "#f47230", "mismatch": "#00b894"}
CELLC = {"text_kept": "#9c9c9c", "audio_fixed": "#257de0", "ignored": "#f47230", "misheard": "#00b894", "audio_broke": "#f2a600"}
CELLN = {"text_kept": "文本可解且保持", "audio_fixed": "音频修正", "ignored": "忽略音频（同静音错答）", "misheard": "听错（改答仍错）", "audio_broke": "音频破坏"}
TAGS = list(CFG["models"]); NAME = {"q2a_instruct": "Qwen2-Audio-7B", "omni3b": "Omni-3B", "voxtral": "Voxtral-Mini-3B"}
FIG = os.path.join(ROOT, "figs"); os.makedirs(FIG, exist_ok=True)
def load(name):
    p = os.path.join(ROOT, "results", name); return json.load(open(p)) if os.path.exists(p) else None

def f1_flow():
    F = {t: load(f"flow_{t}.json") for t in TAGS}; F = {t: v for t, v in F.items() if v}
    if not F: return
    fig, axes = plt.subplots(3, len(F), figsize=(4.6 * len(F), 10), squeeze=False)
    for j, (t, d) in enumerate(F.items()):
        L = d["L"]; x = np.arange(1, L + 1); cur = d["curves"]
        ax = axes[0, j]
        for c in ["text_kept", "audio_fixed", "ignored", "misheard", "audio_broke"]:
            if c in cur["LAST_audio_vs_mismatch"]: ax.plot(x, cur["LAST_audio_vs_mismatch"][c], color=CELLC[c], lw=2, label=f"{CELLN[c]} (n={d['cells'][c]})")
        ax.plot(x, cur["AUD_audio_vs_mismatch"]["all"], color="#444444", lw=1.2, ls="--", label="音频段内（全部题）")
        ax.plot(x, cur["LAST_item_vs_donor_real"]["all"], color="#444444", lw=1.2, ls=":", label="末位：本题 vs 配对题（参考上界）")
        lo, hi = d["window_layers_1idx"]; ax.axvspan(lo - 0.5, hi + 0.5, color="#f3f3f3", zorder=0)
        ax.set_title(f"{NAME[t]}：末位表示位移（真实 vs 错配，1 − cos）"); ax.set_xlabel("层"); ax.set_ylabel("1 − cos")
        if j == 0: ax.legend(fontsize=7.5, frameon=False, loc="upper left")
        ax = axes[1, j]
        for c in ["text_kept", "audio_fixed", "ignored", "misheard", "audio_broke"]:
            if c in cur["att_last_audio"]: ax.plot(x, cur["att_last_audio"][c], color=CELLC[c], lw=2)
        ax.plot(x, cur["att_last_silence"]["all"], color="#444444", lw=1.2, ls="--", label="静音（全部题）")
        ax.axvspan(lo - 0.5, hi + 0.5, color="#f3f3f3", zorder=0); ax.set_title("末 token 对音频段的注意力质量（真实音频，按分组）"); ax.set_xlabel("层"); ax.set_ylabel("注意力质量")
        if j == 0: ax.legend(fontsize=8, frameon=False)
        ax = axes[2, j]; sc = d["window_scalars"]
        keys = [("AUD_audio_vs_mismatch", "音频段内"), ("TXT_audio_vs_mismatch", "文本段"), ("LAST_audio_vs_mismatch", "末位")]
        w = 0.15; cells_ = [c for c in ["text_kept", "audio_fixed", "ignored", "misheard", "audio_broke"] if c in sc["LAST_audio_vs_mismatch"]]
        for k, c in enumerate(cells_):
            vals = [sc[key][c][0] for key, _ in keys]; err = [[sc[key][c][0] - sc[key][c][1] for key, _ in keys], [sc[key][c][2] - sc[key][c][0] for key, _ in keys]]
            ax.bar(np.arange(3) + (k - (len(cells_) - 1) / 2) * w, vals, w * 0.92, color=CELLC[c], yerr=err, error_kw={"lw": 0.8, "color": "#555"}, label=CELLN[c])
        ax.set_xticks(np.arange(3)); ax.set_xticklabels([n for _, n in keys]); ax.set_title(f"窗口层 {lo}–{hi} 均值：真实 vs 错配位移（95% CI）"); ax.set_ylabel("1 − cos")
    fig.suptitle("音频信号在哪一环消失：按五组比较真实音频与同域错配音频造成的表示位移（中心化余弦距离）和末 token 对音频段的注意力质量", fontsize=11, y=1.005)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f1_flow.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

def f2_caption():
    d = load("caption_analysis.json")
    if not d or not d["runs"]: return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]; groups = ["all"] + ["ignored", "audio_fixed", "text_kept", "misheard", "audio_broke"]; w = 0.26
    xs = []; labels = []; pos = 0
    for t in TAGS:
        for v, col in [("e2e", "#9c9c9c"), ("agnostic", "#257de0"), ("aware", "#00b894")]:
            pass
    # per model: bars e2e / agnostic / aware for all and for ignored & audio_fixed cells
    cats = [("all", "全部"), ("ignored", "忽略音频"), ("audio_fixed", "音频修正"), ("text_kept", "文本可解")]
    xt = []; xl = []
    for i, t in enumerate(TAGS):
        for k, (c, cn) in enumerate(cats):
            base = i * (len(cats) + 1) + k
            ra = d["runs"].get(f"{t}__{t}_agnostic"); rw = d["runs"].get(f"{t}__{t}_aware"); rn = d["runs"].get(f"{t}__none_none")
            if not ra and not rw: continue
            ref = (ra or rw)
            e2e = ref["e2e_acc_items"] if c == "all" else ref["by_cell_of_target"].get(c, {}).get("e2e_acc", np.nan)
            vals = [("端到端", e2e, "#9c9c9c")]
            if rn: vals.append(("纯文本", rn["acc_items"] if c == "all" else rn["by_cell_of_target"].get(c, {}).get("cap_acc", np.nan), "#f2a600"))
            if ra: vals.append(("描述→作答", ra["acc_items"] if c == "all" else ra["by_cell_of_target"].get(c, {}).get("cap_acc", np.nan), "#257de0"))
            if rw: vals.append(("带题描述→作答", rw["acc_items"] if c == "all" else rw["by_cell_of_target"].get(c, {}).get("cap_acc", np.nan), "#00b894"))
            for m, (n, val, col) in enumerate(vals):
                ax.bar(base + (m - (len(vals) - 1) / 2) * w * 0.8, 100 * val, w * 0.75, color=col, label=n if (i == 0 and k == 0) else None)
            xt.append(base); xl.append(cn)
            if k == 0: ax.text(base + (len(cats) - 1) / 2, 103, NAME[t], ha="center", fontsize=9.5, color="#191919", fontweight="bold")
    ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=8.5); ax.set_ylabel("准确率 %"); ax.set_title("端到端 vs 先描述再纯文本作答（同一模型，全部旋转的逐题均值；分组按原顺序定义）"); ax.set_ylim(0, 112); ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    ax = axes[1]; M = d.get("matrix_aware") or {}
    A = np.array([[(M.get(t, {}).get(s) or np.nan) * 100 for s in TAGS] for t in TAGS])
    im = ax.imshow(A, cmap="Blues", vmin=np.nanmin(A) - 5 if np.isfinite(A).any() else 0, vmax=np.nanmax(A) + 2 if np.isfinite(A).any() else 1)
    for i in range(len(TAGS)):
        for j in range(len(TAGS)):
            if np.isfinite(A[i, j]): ax.text(j, i, f"{A[i,j]:.1f}", ha="center", va="center", fontsize=9, color="#191919")
    ax.set_xticks(range(len(TAGS))); ax.set_xticklabels([NAME[s] for s in TAGS], fontsize=8, rotation=20); ax.set_yticks(range(len(TAGS))); ax.set_yticklabels([NAME[t] for t in TAGS], fontsize=8)
    ax.set_xlabel("描述来源模型"); ax.set_ylabel("作答模型（纯文本）"); ax.set_title("带题描述 → 跨模型作答准确率 %"); ax.grid(False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f2_caption.png"), dpi=150); plt.close(fig)

def f3_bias():
    D = {t: load(f"debias_{t}.json") for t in TAGS}; D = {t: v for t, v in D.items() if v}
    if not D: return
    fig, axes = plt.subplots(2, len(D), figsize=(5.0 * len(D), 7.4), squeeze=False)
    for j, (t, d) in enumerate(D.items()):
        ax = axes[0, j]; w = 0.26
        for k, c in enumerate(["audio", "silence", "mismatch"]):
            ax.bar(np.arange(4) + (k - 1) * w, np.array(d[f"bias_{c}"]["letter_marginal_K4"]) * 100, w * 0.9, color=COND[c], label={"audio": "真实音频", "silence": "静音", "mismatch": "错配音频"}[c])
        ax.axhline(25, color="#444", lw=1, ls="--"); ax.set_xticks(range(4)); ax.set_xticklabels(list("ABCD")); ax.set_ylabel("预测字母占比 %（金标均匀 25%）")
        ax.set_title(f"{NAME[t]}：全部旋转下的预测字母分布", fontsize=10); 
        if j == 0: ax.legend(frameon=False, fontsize=8)
        ax = axes[1, j]
        names = [("perm_hard_vote", "4 旋转内容投票 (K 次前向)"), ("perm_soft_average", "4 旋转 logprob 平均 (K 次前向)")]
        vals = [d[k]["delta_vs_native"] * 100 for k, _ in names]; errs = [[d[k]["delta_vs_native"] * 100 - d[k]["ci95"][0] * 100 for k, _ in names], [d[k]["ci95"][1] * 100 - d[k]["delta_vs_native"] * 100 for k, _ in names]]
        deb = d["debias"]; dn = [("full_silenceprior", "静音先验去偏，全集估计 (1 次前向)"), ("full_audioprior", "音频先验去偏，全集估计 (1 次前向)"), ("n20_silenceprior", "静音先验去偏，20 题估计 (1 次前向)")]
        for k, n in dn:
            v = deb[k]; names.append((k, n))
            if "ci95" in v: vals.append(v["delta_vs_native"] * 100); errs[0].append(v["delta_vs_native"] * 100 - v["ci95"][0] * 100); errs[1].append(v["ci95"][1] * 100 - v["delta_vs_native"] * 100)
            else: vals.append(v["delta_mean"] * 100); errs[0].append(v["delta_mean"] * 100 - v["delta_p5_p95"][0] * 100); errs[1].append(v["delta_p5_p95"][1] * 100 - v["delta_mean"] * 100)
        cols = ["#9c9c9c", "#9c9c9c", "#f47230", "#257de0", "#f47230"]
        ax.barh(np.arange(len(names)), vals, color=cols, xerr=errs, error_kw={"lw": 0.8, "color": "#555"}); ax.axvline(0, color="#444", lw=1)
        ax.set_yticks(np.arange(len(names))); ax.set_yticklabels([n for _, n in names], fontsize=7.5); ax.invert_yaxis(); ax.set_xlabel("Δ 准确率 pp vs 原生（95% CI / 5–95% 子集范围）"); ax.set_title("无标签去偏与多前向聚合")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f3_bias.png"), dpi=150); plt.close(fig)

def f4_subset():
    d = load("subset_labels.json")
    if not d: return
    res = d["subset_results"]; sets = [("all", "全部 1000"), ("union_r0", "任一模型静音答错"), ("intersection_r0", "三模型静音都答错"), ("intersection_stable", "三模型所有旋转静音都错")]
    fig, ax = plt.subplots(figsize=(9, 4.2)); w = 0.26
    for i, t in enumerate(TAGS):
        vals = [res[s][t]["native"] * 100 for s, _ in sets]
        ax.bar(np.arange(len(sets)) + (i - 1) * w, vals, w * 0.9, color=["#257de0", "#00b894", "#f47230"][i], label=NAME[t])
        for k, v in enumerate(vals): ax.text(k + (i - 1) * w, v + 0.8, f"{v:.0f}", ha="center", fontsize=8, color="#191919")
    ax.axhline(25, color="#444", lw=1, ls="--"); ax.set_xticks(range(len(sets))); ax.set_xticklabels([f"{n}\n(n={res[s]['n']})" for s, n in sets], fontsize=8.5)
    ax.set_ylabel("原生准确率 %（旋转均值）"); ax.set_title("“必须听音频”子集上的原生准确率（静音条件下答错的题）"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f4_subset.png"), dpi=150); plt.close(fig)

if __name__ == "__main__":
    which = sys.argv[1:] or ["f1", "f2", "f3", "f4"]
    for w in which: {"f1": f1_flow, "f2": f2_caption, "f3": f3_bias, "f4": f4_subset}[w]()
    print("figs:", sorted(os.listdir(FIG)))
