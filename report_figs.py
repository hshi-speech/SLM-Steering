"""Figures for TFO-01 (static PNG; validated default categorical palette: audio=blue, silence=orange, mismatch=aqua)."""
import json, os, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
C = {"audio": "#257de0", "silence": "#f47230", "mismatch": "#00b894", "noise": "#f2a600", "reverse": "#ee7fac", "other": "#9c9c9c", "text": "#191919", "sub": "#666666"}
NAMES = {"q2a_instruct": "Qwen2-Audio-7B-Instruct", "omni3b": "Qwen2.5-Omni-3B", "voxtral": "Voxtral-Mini-3B"}
plt.rcParams.update({"font.family": ["Noto Sans CJK SC", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": C["text"], "xtick.color": C["sub"], "ytick.color": C["sub"], "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.6})

def load(kind, s):
    p = f"results/{kind}_{s}.json"
    return json.load(open(p)) if os.path.exists(p) else None

def sets_available(prefix):
    return [t for t in ["q2a_instruct", "omni3b", "voxtral"] if os.path.exists(f"results/diag_{prefix}_{t}.json")]

def fig_layer_curves(prefix, out):
    tags = sets_available(prefix)
    if not tags: return False
    fig, axes = plt.subplots(2, len(tags), figsize=(4.2 * len(tags), 5.6), squeeze=False)
    for j, t in enumerate(tags):
        D = load("diag", f"{prefix}_{t}"); L = D["L"]; w0, w1 = D["window_1idx"]; x = np.arange(1, L + 1)
        for row, key, title in [(0, "gold_top1_wrong", "错题：gold 在该层为第一名的比例 (%)"), (1, "b_top1_correct", "答对题：b（末层第二名）在该层为第一名的比例 (%)")]:
            ax = axes[row, j]; ax.axvspan(w0 - 0.5, w1 + 0.5, color="#f3f3f3", zorder=0, lw=0)
            ends = []
            for c in [c for c in ["audio", "silence", "mismatch"] if c in D["layer_curves"]]:
                y = np.array(D["layer_curves"][c][key]) * 100; ax.plot(x, y, color=C[c], lw=2, label={"audio": "真实音频", "silence": "静音", "mismatch": "错配音频"}[c])
                ends.append([c, float(y[-1]), float(y[-3])])
            # direct labels at the right end, pushed apart by a minimum gap (in data units)
            gap = (100 if row == 0 else 60) * 0.06; ends.sort(key=lambda e: e[2]); pos = [e[2] for e in ends]
            for k in range(1, len(pos)):
                if pos[k] - pos[k - 1] < gap: pos[k] = pos[k - 1] + gap
            for (c, _, _), yy in zip(ends, pos): ax.text(x[-1] + 0.4, yy, {"audio": "真实", "silence": "静音", "mismatch": "错配"}[c], color=C[c], va="center", fontsize=8)
            ax.set_xlim(1, L + 3); ax.set_ylim(0, 100 if row == 0 else 60); ax.set_xlabel("decoder block（1 起）")
            if j == 0: ax.set_ylabel(title, fontsize=8)
            if row == 0: ax.set_title(f"{NAMES[t]} (n 错={D['n_wrong']}, 对={D['n_correct']})", fontsize=9)
            ax.text(w0, ax.get_ylim()[1] * 0.95, f"窗口 {w0}–{w1}", color=C["sub"], fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig); return True

def fig_support_groups(prefix, out):
    tags = sets_available(prefix)
    if not tags: return False
    fig, axes = plt.subplots(1, len(tags), figsize=(4.3 * len(tags), 3.6), squeeze=False)
    groups = [("b_correct", "b 正确"), ("a_correct", "a 正确"), ("both_wrong", "两者均错")]
    for j, t in enumerate(tags):
        D = load("diag", f"{prefix}_{t}"); ax = axes[0, j]; conds = [c for c in ["audio", "silence", "mismatch"] if c in D["conds"]]
        wdt = 0.8 / len(conds)
        for k, c in enumerate(conds):
            vals = [D["b_support_by_group"][g][c]["stable_rate"] for g, _ in groups]
            xs = np.arange(len(groups)) + (k - (len(conds) - 1) / 2) * wdt
            ax.bar(xs, vals, width=wdt - 0.04, color=C[c], label={"audio": "真实音频", "silence": "静音", "mismatch": "错配音频"}[c], zorder=2)
            for xx, v in zip(xs, vals): ax.text(xx, v + 0.6, f"{v:.1f}", ha="center", fontsize=7, color=C["text"])
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([f"{g}\n(n={D['b_support_by_group'][k]['n']})" for k, g in groups], fontsize=8)
        ax.set_title(NAMES[t], fontsize=9); ax.set_ylim(0, max(35, ax.get_ylim()[1]))
        if j == 0: ax.set_ylabel("b 在窗口内获得稳定支持的比例 (%)", fontsize=8)
        if j == len(tags) - 1: ax.legend(frameon=False, fontsize=8)
    fig.suptitle("a、b 固定为真实音频末层前两名；换成静音 / 错配音频的中间层轨迹后 b 的支持率", fontsize=9, color=C["sub"])
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig); return True

def fig_flips(prefix, out):
    tags = [t for t in ["q2a_instruct", "omni3b", "voxtral"] if os.path.exists(f"results/score_{prefix}_{t}.json")]
    if not tags: return False
    methods = [("main", "主方法"), ("majority_only", "仅严格多数"), ("consecutive_only", "仅连续 3 层"), ("majority_vote", "窗口多数投票"), ("silence_traj", "静音轨迹"), ("mismatch_traj", "错配轨迹"), ("equal_trigger_margin", "等触发数·最小间隔")]
    fig, axes = plt.subplots(1, len(tags), figsize=(4.6 * len(tags), 3.8), squeeze=False)
    for j, t in enumerate(tags):
        S = load("score", f"{prefix}_{t}"); ax = axes[0, j]; ms = [(m, n) for m, n in methods if m in S["methods"]]
        y = np.arange(len(ms))[::-1]
        wr = np.array([S["methods"][m]["wrong_to_right"] for m, _ in ms]); rw = np.array([S["methods"][m]["right_to_wrong"] for m, _ in ms]); ww = np.array([S["methods"][m]["wrong_to_wrong"] for m, _ in ms])
        ax.barh(y, wr, color=C["audio"], label="错→对", height=0.6, zorder=2); ax.barh(y, -rw, color=C["silence"], label="对→错", height=0.6, zorder=2); ax.barh(y, -ww, left=-rw, color=C["other"], label="错→错", height=0.6, zorder=2)
        for yy, a_, b_, c_, (m, _) in zip(y, wr, rw, ww, ms):
            ax.text(a_ + max(wr.max(), (rw + ww).max()) * 0.02, yy, f"净 {a_ - b_:+d} (Δ {S['methods'][m]['delta_pp']:+.2f} pp)", va="center", fontsize=7, color=C["text"])
        ax.set_yticks(y); ax.set_yticklabels([n for _, n in ms], fontsize=8); ax.axvline(0, color="#999999", lw=0.8)
        lim = max(wr.max(), (rw + ww).max()) * 1.9; ax.set_xlim(-lim, lim); ax.set_title(f"{NAMES[t]}：改答分解（行数，{S['rows']} 行）", fontsize=9); ax.set_xlabel("← 变差的改答数 | 修对的改答数 →", fontsize=8)
        if j == 0: ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig); return True

def fig_examples(prefix, out, tag="q2a_instruct"):
    D = load("diag", f"{prefix}_{tag}")
    if D is None: return False
    cases = [("success", e) for e in D["examples"]["success"][:4]] + [("failure", e) for e in D["examples"]["failure"][:4]]
    if not cases: return False
    L = D["L"]; w0, w1 = D["window_1idx"]
    fig, ax = plt.subplots(figsize=(0.26 * L + 4.5, 0.42 * len(cases) + 1.2))
    for k, (kind, e) in enumerate(cases):
        yy = len(cases) - 1 - k
        for l, ch in enumerate(e["top1_audio"]):
            col = C["audio"] if ch == e["gold"] else (C["silence"] if ch == e["a"] else (C["mismatch"] if ch == e["b"] else C["other"]))
            ax.text(l + 1, yy, ch, ha="center", va="center", fontsize=7.5, color=col, fontweight="bold" if ch == e["gold"] else "normal")
        ax.text(0.2, yy, f"{'修对' if kind == 'success' else '改错'} | {e['task']} | a={e['a']} b={e['b']} gold={e['gold']} | 间隔 {e['margin_last']:.2f}", ha="right", va="center", fontsize=7.5, color=C["text"])
    ax.axvspan(w0 - 0.5, w1 + 0.5, color="#f3f3f3", zorder=0, lw=0); ax.set_xlim(-14, L + 1); ax.set_ylim(-0.7, len(cases) - 0.3); ax.set_yticks([]); ax.grid(False)
    ax.set_xticks([1, w0, w1, L]); ax.set_xlabel("各 decoder block 的第一名字母（蓝=gold，橙=末层答案 a，青=末层第二名 b，灰=其他；阴影=窗口）", fontsize=8)
    ax.set_title(f"{NAMES[tag]}：主方法改答案例的层间轨迹", fontsize=9); fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig); return True

def fig_coverage(prefix, out):
    tags = sets_available(prefix)
    if not tags: return False
    fig, ax = plt.subplots(figsize=(6.4, 3.2)); ranks = ["rank2", "rank3", "rank4"]
    wdt = 0.8 / len(tags)
    for k, t in enumerate(tags):
        D = load("diag", f"{prefix}_{t}"); cnt = D["coverage"]["gold_rank_among_wrong"]; n = D["n_wrong"]
        vals = [100 * cnt.get(r, 0) / n for r in ranks]; vals.append(100 * sum(v for r, v in cnt.items() if r not in ranks) / n)
        xs = np.arange(4) + (k - (len(tags) - 1) / 2) * wdt; col = [C["audio"], C["silence"], C["mismatch"]][k]
        ax.bar(xs, vals, width=wdt - 0.04, color=col, label=NAMES[t], zorder=2)
        for xx, v in zip(xs, vals): ax.text(xx, v + 0.8, f"{v:.0f}", ha="center", fontsize=7)
    ax.set_xticks(range(4)); ax.set_xticklabels(["第 2 名 (=b)", "第 3 名", "第 4 名", "第 5 名及以后"]); ax.set_ylabel("占错题行的比例 (%)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("错题中 gold 在末层的名次：只允许改到 b 的覆盖上限", fontsize=9); fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig); return True

if __name__ == "__main__":
    prefix = sys.argv[1] if len(sys.argv) > 1 else "fml"
    made = {}
    made["f1_layer_curves"] = fig_layer_curves(prefix, f"figs/{prefix}_f1_layer_curves.png")
    made["f2_support_groups"] = fig_support_groups(prefix, f"figs/{prefix}_f2_support_groups.png")
    made["f3_flips"] = fig_flips(prefix, f"figs/{prefix}_f3_flips.png")
    made["f4_examples"] = fig_examples(prefix, f"figs/{prefix}_f4_examples.png")
    made["f5_coverage"] = fig_coverage(prefix, f"figs/{prefix}_f5_coverage.png")
    print(prefix, made)
