"""Figures for TFO-03 (each figure is skipped when its results are missing). figs/f1_p0.png, f2_gain.png, f3_fixbreak.png, f4_tracking.png, f5_mech.png"""
import sys, os, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo3.common import CFG, ROOT, TAGS
plt.rcParams.update({"font.family": ["Noto Sans CJK SC", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#bbbbbb", "axes.titlesize": 11})
BLUE, ORANGE, AQUA, GRAY, YELLOW, PURPLE = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#f2a600", "#8e6cc7"
NAME = {"omni3b": "Omni-3B", "q2a_instruct": "Qwen2-Audio-7B", "voxtral": "Voxtral-Mini-3B"}
FIG = os.path.join(ROOT, "figs"); os.makedirs(FIG, exist_ok=True)
def load(name):
    p = os.path.join(ROOT, "results", name); return json.load(open(p)) if os.path.exists(p) else None

def f1_p0():
    have = [t for t in TAGS if os.path.exists(os.path.join(ROOT, "results", f"p0_rows_{t}.npz"))]
    if not have: return
    fig, axes = plt.subplots(2, len(have), figsize=(4.8 * len(have), 8.2), squeeze=False)
    for j, t in enumerate(have):
        z = np.load(os.path.join(ROOT, "results", f"p0_rows_{t}.npz"), allow_pickle=True); P0 = load(f"p0_{t}.json")
        I = z["cell"].astype(str) == "ignored"; dS = z["dS"][I]; dM = z["dM"][I]
        ax = axes[0, j]; rng = np.random.default_rng(0); jit = lambda v: v + rng.uniform(-0.04, 0.04, len(v))
        ax.scatter(jit(dS), jit(dM), s=7, alpha=0.35, color=BLUE, edgecolors="none")
        ax.axvline(0.1, color=GRAY, lw=1, ls="--"); ax.axvline(-0.1, color=GRAY, lw=1, ls="--"); ax.axhline(0, color=GRAY, lw=1, ls=":")
        lim = max(3, np.percentile(np.abs(np.concatenate([dS, dM])), 98)); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        sw = P0["same_wrong_all"]; g = sw["groups"]["0.1"]
        ax.set_title(f"{NAME[t]}：同错组 ΔS 与 ΔM（{sw['rows']} 行 / {sw['items']} 题）")
        ax.set_xlabel("ΔS = m(真实) − m(静音)   m = z(金标) − z(所选错项)"); ax.set_ylabel("ΔM = m(真实) − m(错配)")
        ax.text(0.02, 0.97, f"增强 {100*g['support_up']:.0f}% · 不变 {100*g['support_flat']:.0f}% · 减弱 {100*g['support_down']:.0f}%\nΔS>0 且 ΔM>0：{100*sw['frac_both_pos']:.0f}%", transform=ax.transAxes, va="top", fontsize=8.5,
                bbox=dict(boxstyle="round", fc="white", ec="#dddddd"))
        ax = axes[1, j]
        bins = np.arange(-3.0625, 3.07, 0.125)
        ax.hist(np.clip(dS, -3, 3), bins=bins, color=BLUE, alpha=0.85, label="ΔS（vs 静音）")
        ax.hist(np.clip(dM, -3, 3), bins=bins, color=AQUA, alpha=0.5, label="ΔM（vs 错配）")
        ax.axvline(0, color=GRAY, lw=1); ax.set_xlabel("logit 差（bf16 分辨率 0.125；±3 处截断）"); ax.set_ylabel("行数"); ax.legend(frameon=False, fontsize=8.5)
        ax.set_title(f"中位数 ΔS {sw['dS_median']:+.3f}，翻转还差（中位）{sw['gap_to_flip_median']:.2f}")
    fig.suptitle("P0：最终答案不变时，真实音频是否仍抬高了正确候选？（TFO-01 缓存，逐排列）", fontsize=12, y=0.995)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f1_p0.png"), dpi=150); plt.close(fig)

ORDER = ["F", "FQ", "RQ", "FN", "L", "RR", "LN", "LS", "LM", "XNSQO"]
LAB = {"F": "F  Q X O", "FQ": "FQ  Q X Q O", "RQ": "RQ  X Q Q O", "FN": "FN  N X Q O", "L": "L  X Q X Q O", "RR": "RR  X X Q Q O", "LN": "LN  X N X Q O", "LS": "LS  X Q S Q O", "LM": "LM  X Q M Q O", "XNSQO": "X N S Q O"}
COL = {"F": BLUE, "FQ": BLUE, "RQ": GRAY, "FN": GRAY, "L": ORANGE, "RR": GRAY, "LN": GRAY, "LS": YELLOW, "LM": AQUA, "XNSQO": YELLOW}

def f2_gain():
    S = {t: load(f"score_{t}.json") for t in TAGS}; S = {t: s for t, s in S.items() if s and "B" in s["conditions"]}
    if not S: return
    fig, axes = plt.subplots(1, len(S), figsize=(max(5.6 * len(S), 9), 5.6), squeeze=False)
    for j, (t, s) in enumerate(S.items()):
        ax = axes[0, j]; ys, labels = [], []
        for k, c in enumerate(ORDER):
            cm = s["comparisons"].get(f"{c}-B")
            if not cm: continue
            y = len(ys); ys.append(y); labels.append(LAB[c])
            ax.barh(y, cm["delta_pp"], color=COL[c], height=0.62)
            ax.errorbar(cm["delta_pp"], y, xerr=[[cm["delta_pp"] - cm["ci95"][0]], [cm["ci95"][1] - cm["delta_pp"]]], fmt="none", ecolor="#333333", elinewidth=1.2, capsize=3)
            ax.text(max(cm["ci95"][1], 0) + 0.15, y, f"{cm['delta_pp']:+.2f}", va="center", fontsize=8.5)
        ax.axvline(0, color="#333333", lw=1); ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=9); ax.invert_yaxis()
        ax.set_xlabel("相对 B（X Q O）的逐题准确率变化 (pp)，95% 簇 bootstrap CI"); ax.set_title(f"{NAME[t]}：B = {s['conditions']['B']['acc_item']:.2f}%")
        xl = ax.get_xlim(); ax.set_xlim(min(xl[0], -1), max(xl[1] + 1.2, 1))
    fig.suptitle("P1/P2：各条件相对原生基线 B 的净收益\n蓝 = 问题前置，橙 = 带问题重听，灰 = 对照，黄 / 青 = 第二段为静音 / 错配", fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f2_gain.png"), dpi=150); plt.close(fig)

def f3_fixbreak():
    S = {t: load(f"score_{t}.json") for t in TAGS}; S = {t: s for t, s in S.items() if s and "B" in s["conditions"]}
    if not S: return
    fig, axes = plt.subplots(1, len(S), figsize=(5.2 * len(S), 4.8), squeeze=False)
    for j, (t, s) in enumerate(S.items()):
        ax = axes[0, j]; conds = [c for c in ORDER if f"{c}-B" in s["comparisons"]]; x = np.arange(len(conds)); w = 0.27
        wr = [s["comparisons"][f"{c}-B"]["wrong_to_right"] for c in conds]; rw = [s["comparisons"][f"{c}-B"]["right_to_wrong"] for c in conds]; ww = [s["comparisons"][f"{c}-B"]["wrong_to_wrong"] for c in conds]
        ax.bar(x - w, wr, w, color=BLUE, label="修对（错→对）"); ax.bar(x, rw, w, color=ORANGE, label="改错（对→错）"); ax.bar(x + w, ww, w, color=GRAY, label="错换错")
        for k, c in enumerate(conds): ax.text(x[k], max(wr[k], rw[k], ww[k]) + 8, f"净 {wr[k]-rw[k]:+d}", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(conds, fontsize=9); ax.set_ylabel("行数（3,974 行）"); ax.set_title(f"{NAME[t]}：相对 B 的修对 / 改错 / 错换错")
        if j == 0: ax.legend(frameon=False, fontsize=8.5)
        ax.set_ylim(0, max(max(wr), max(rw), max(ww)) * 1.25 + 10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f3_fixbreak.png"), dpi=150); plt.close(fig)

def f4_tracking():
    S = {t: load(f"score_{t}.json") for t in TAGS}; S = {t: s for t, s in S.items() if s and s.get("p0_tracking") and "B" in s["conditions"]}
    if not S: return
    groups = ["support_up", "support_flat", "support_down", "misheard", "audio_fixed", "text_kept"]
    GN = {"support_up": "同错·支持增强", "support_flat": "同错·不变", "support_down": "同错·减弱", "misheard": "听错", "audio_fixed": "音频修正", "text_kept": "文本可解"}
    conds = ["B", "FQ", "RQ", "L", "RR", "LS"]; CC = {"B": "#333333", "FQ": BLUE, "RQ": GRAY, "L": ORANGE, "RR": "#c8c8c8", "LS": YELLOW}
    fig, axes = plt.subplots(1, len(S), figsize=(5.4 * len(S), 4.8), squeeze=False)
    for j, (t, s) in enumerate(S.items()):
        ax = axes[0, j]; tr = s["p0_tracking"]; gs = [g for g in groups if g in tr]; x = np.arange(len(gs)); cs = [c for c in conds if c in s["conditions"]]; w = 0.8 / len(cs)
        for k, c in enumerate(cs):
            ax.bar(x + (k - (len(cs) - 1) / 2) * w, [tr[g]["acc"][c] for g in gs], w, color=CC[c], label=c)
        ax.set_xticks(x); ax.set_xticklabels([f"{GN[g]}\n(n={tr[g]['rows']})" for g in gs], fontsize=8); ax.set_ylabel("该组内准确率 (%)，题等权"); ax.set_title(f"{NAME[t]}：P0 固定分组在各条件下的命中率")
        if j == 0: ax.legend(frameon=False, fontsize=8.5, ncol=3)
        ax.set_ylim(0, 105)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f4_tracking.png"), dpi=150); plt.close(fig)

def f5_mech():
    M = {t: load(f"mech_{t}.json") for t in TAGS}; M = {t: m for t, m in M.items() if m}
    if not M: return
    fig, axes = plt.subplots(1, len(M), figsize=(5.2 * len(M), 4.6), squeeze=False)
    for j, (t, m) in enumerate(M.items()):
        ax = axes[0, j]; L = m["L"]; x = np.arange(1, L + 1); cv = m["curves"]
        ax.plot(x, cv["AUD1_F_vs_B"], color=BLUE, lw=2, label="音频段：F（问题在前）vs B")
        ax.plot(x, cv["AUD1_FN_vs_B"], color=GRAY, lw=2, label="音频段：FN（中性前缀）vs B")
        ax.plot(x, cv["L_AUD2_vs_L_AUD1"], color=ORANGE, lw=2, label="L：第二段 vs 第一段（同一音频）")
        ax.plot(x, cv["B_AUD1_item_vs_other_item"], color="#444444", lw=1.2, ls=":", label="参考：不同题的音频段")
        lo, hi = m["window_1idx"]; ax.axvspan(lo - 0.5, hi + 0.5, color="#f3f3f3", zorder=0)
        ax.set_xlabel("层"); ax.set_ylabel("中心化余弦距离"); ax.set_title(f"{NAME[t]}：相同音频在不同文本上下文中的 decoder 表示（{len(m['sample_items'])} 题）")
        if j == 0: ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f5_mech.png"), dpi=150); plt.close(fig)

if __name__ == "__main__":
    for f in [f1_p0, f2_gain, f3_fixbreak, f4_tracking, f5_mech]:
        try: f(); print("ok", f.__name__)
        except Exception as e: print("FAIL", f.__name__, repr(e))
