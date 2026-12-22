"""Figures for TFO-04. figs/f1_complement.png f2_oracle.png f3_support.png f4_coverage.png f5_gain_cost.png"""
import sys, os, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo4.data import CFG, ROOT, POOL
plt.rcParams.update({"font.family": ["Noto Sans CJK SC", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#bbbbbb", "axes.titlesize": 11})
BLUE, ORANGE, AQUA, GRAY, YELLOW, PURPLE, DARK = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#f2a600", "#8e6cc7", "#333333"
NAME = {"omni3b": "Omni-3B", "q2a_instruct": "Qwen2-Audio-7B", "voxtral": "Voxtral-Mini-3B"}; TAGS = CFG["models"]; FIG = os.path.join(ROOT, "figs"); os.makedirs(FIG, exist_ok=True)
def J(p):
    p = os.path.join(ROOT, "results", p + ".json"); return json.load(open(p)) if os.path.exists(p) else None

def f1():
    C = {t: J(f"complement_{t}") for t in TAGS}; C = {t: c for t, c in C.items() if c}
    if not C: return
    paths = [p for p in POOL if p != "B"]
    fig, axes = plt.subplots(2, len(C), figsize=(5.2 * len(C), 8.6), squeeze=False)
    for j, (t, c) in enumerate(C.items()):
        ax = axes[0, j]; M = np.array([[c["fix_jaccard"][f"{p}|{q}"] or 0 for q in paths] for p in paths])
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1); ax.set_xticks(range(len(paths))); ax.set_xticklabels(paths); ax.set_yticks(range(len(paths))); ax.set_yticklabels(paths); ax.grid(False)
        for a_ in range(len(paths)):
            for b_ in range(len(paths)): ax.text(b_, a_, f"{M[a_,b_]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if M[a_, b_] > 0.6 else "#222")
        ax.set_title(f"{NAME[t]}：各路径修对集合的 Jaccard"); 
        ax = axes[1, j]; cats = ["both_right", "B_only_right", "P_only_right", "both_wrong_same", "both_wrong_diff"]; CN = {"both_right": "都对", "B_only_right": "仅 B 对（改错）", "P_only_right": "仅路径对（修对）", "both_wrong_same": "同错", "both_wrong_diff": "错换错"}
        x = np.arange(len(paths)); bottom = np.zeros(len(paths)); cols = {"both_right": "#dddddd", "B_only_right": ORANGE, "P_only_right": BLUE, "both_wrong_same": GRAY, "both_wrong_diff": YELLOW}
        for cat in cats[1:]:
            v = np.array([c["paths"][p]["matrix"][cat]["rows"] for p in paths]); ax.bar(x, v, 0.6, bottom=bottom, color=cols[cat], label=CN[cat]); bottom += v
        ax.set_xticks(x); ax.set_xticklabels(paths); ax.set_ylabel("行数（不含“都对”）"); ax.set_title("相对 B 的分歧矩阵（行）")
        if j == 0: ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f1_complement.png"), dpi=150); plt.close(fig)

def f2():
    C = {t: J(f"complement_{t}") for t in TAGS}; C = {t: c for t, c in C.items() if c}
    if not C: return
    fig, axes = plt.subplots(1, len(C), figsize=(5.2 * len(C), 4.6), squeeze=False)
    for j, (t, c) in enumerate(C.items()):
        ax = axes[0, j]; cv = c["oracle_random_order_curve"]; x = np.array(cv["n_paths"])
        ax.plot(x, cv["mean"], color=BLUE, lw=2, marker="o", ms=4, label="固定池随机次序累积 oracle（1,000 次均值）"); ax.fill_between(x, cv["p5"], cv["p95"], color=BLUE, alpha=0.15)
        rot = c["oracle_rotations_of_B"]["n_rotations"]; ax.plot([int(k) for k in rot], list(rot.values()), color=GRAY, lw=2, marker="s", ms=4, ls="--", label="对照：B 的 n 个选项旋转（按内容）")
        ax.axhline(c["oracle_B_or_random_option"]["expected"], color=YELLOW, lw=1.5, ls=":", label="对照：B ∪ 随机选项（2 路径）")
        ax.scatter([2], [c["paths"]["L"]["oracle_B_or_P_item"]], color=ORANGE, zorder=5, s=50, label="B ∪ L"); ax.scatter([2], [c["oracle_B_or_B_dup"]], color=PURPLE, zorder=5, s=40, marker="^", label="B ∪ B_dup（数值重复）")
        ax.scatter([2], [c["B_topk_coverage_item"]["top2"]], color=DARK, zorder=5, s=40, marker="x", label="B top-2 覆盖"); ax.scatter([3], [c["B_topk_coverage_item"]["top3"]], color=DARK, zorder=5, s=40, marker="x")
        ax.set_xlabel("路径数（含 B）"); ax.set_ylabel("候选并集 oracle 准确率 (%)"); ax.set_title(f"{NAME[t]}：候选覆盖（oracle 只描述覆盖，不是收益）")
        if j == 0: ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f2_oracle.png"), dpi=150); plt.close(fig)

def f3():
    S = {t: J(f"signals_{t}") for t in TAGS}; S = {t: s for t, s in S.items() if s}
    if not S: return
    fig, axes = plt.subplots(2, len(S), figsize=(5.2 * len(S), 8.4), squeeze=False)
    for j, (t, s) in enumerate(S.items()):
        r = s["paths"]["L"]; ax = axes[0, j]; keys = [k for k in ["pos/strong", "pos/moderate", "zero/flat", "neg/moderate", "neg/strong"] if k in r["groups_dS"]]
        keys2 = [k for k in ["pos/flat", "neg/flat"] if k in r["groups_dS"]]; keys = keys + keys2
        vals = [r["groups_dS"][k]["mean_u_item_weighted"] for k in keys]; ns = [r["groups_dS"][k]["rows"] for k in keys]
        cols = [BLUE if k.startswith("pos") else (ORANGE if k.startswith("neg") else GRAY) for k in keys]
        ax.bar(range(len(keys)), vals, color=cols); ax.axhline(0, color=DARK, lw=1); ax.set_xticks(range(len(keys))); ax.set_xticklabels([f"{k}\n(n={n_})" for k, n_ in zip(keys, ns)], fontsize=7.5, rotation=30, ha="right"); ax.set_ylabel("平均净效用 u（题等权）")
        ax.set_title(f"{NAME[t]}：B/L 分歧行按 ΔS 符号 × 强度"); 
        ax = axes[1, j]; tab = r["crosstab"]; keys = sorted(tab); x = np.arange(len(keys))
        ax.bar(x - 0.2, [tab[k]["dS>0"]["mean_u"] if tab[k]["dS>0"]["mean_u"] is not None else 0 for k in keys], 0.4, color=BLUE, label="ΔS>0")
        ax.bar(x + 0.2, [tab[k]["dS<=0"]["mean_u"] if tab[k]["dS<=0"]["mean_u"] is not None else 0 for k in keys], 0.4, color=ORANGE, label="ΔS≤0")
        ax.axhline(0, color=DARK, lw=1); ax.set_xticks(x); ax.set_xticklabels([f"{k} ({tab[k]['dS>0']['rows']}/{tab[k]['dS<=0']['rows']})" for k in keys], fontsize=6, rotation=90); ax.set_ylabel("平均 u")
        mt = r["matched"]["rank x G x dP"]; ax.set_title(f"分层匹配：加权差 {mt['weighted_mean_u_diff_pos_minus_nonpos']:+.3f}，簇置换 p={mt['perm_p_cluster_swap']}", fontsize=10)
        if j == 0: ax.legend(frameon=False, fontsize=8)
    fig.suptitle("下排：层 = b 在 B 的排名（r2 / r3+）× G 三分位（G0–G2）× d_L 三分位（d0–d2）；括号为 ΔS>0 / ΔS≤0 的行数", fontsize=9.5, y=0.005)
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(os.path.join(FIG, "f3_support.png"), dpi=150); plt.close(fig)

def f4():
    S = {t: J(f"signals_{t}") for t in TAGS}; S = {t: s for t, s in S.items() if s}
    if not S: return
    sigs = [("dS (d_B - d_B_S)", BLUE, "ΔS（声学，+B_S）"), ("cd_B (2d_B - d_B_S)", AQUA, "2d_B − d_B_S（对比解码）"), ("avg_pref (d_P + d_B)", ORANGE, "d_L + d_B（两路径平均）"), ("d_P (L margin for b)", YELLOW, "d_L"), ("-G (B gap)", GRAY, "−G（B 的差距）"), ("support_other (pool minus B,P)", PURPLE, "其他 6 路径支持率"), ("random (200 orders)", DARK, "随机")]
    fig, axes = plt.subplots(1, len(S), figsize=(5.2 * len(S), 4.6), squeeze=False)
    for j, (t, s) in enumerate(S.items()):
        ax = axes[0, j]; r = s["paths"]["L"]
        for key, col, lab in sigs:
            if key not in r["signals"]: continue
            cv = r["signals"][key]["coverage"]; xs = [100 * float(c) for c in cv]; ys = [cv[c]["delta_acc_item_pp"] if "delta_acc_item_pp" in cv[c] else cv[c]["delta_acc_mean"] for c in cv]
            ax.plot(xs, ys, marker="o", ms=4, lw=2 if key.startswith("dS") else 1.4, color=col, ls=":" if key.startswith("random") else "-", label=lab)
        ax.axhline(0, color=DARK, lw=1); ax.set_xlabel("接受的分歧行比例 (%)（按信号排序，固定 10/25/50/100）"); ax.set_ylabel("相对 B 的逐题 ΔAcc (pp)"); ax.set_title(f"{NAME[t]}：同覆盖净收益（B/L 分歧 {r['n_disagree_rows']} 行）")
        if j == 0: ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f4_coverage.png"), dpi=150); plt.close(fig)

def f5():
    S = {t: J(f"score_{t}") for t in TAGS}; S = {t: s for t, s in S.items() if s}
    if not S: return
    fig, axes = plt.subplots(1, len(S), figsize=(5.2 * len(S), 4.6), squeeze=False)
    show = {"main": (ORANGE, "主规则"), "abl_no_dS": (YELLOW, "无 ΔS 消融"), "avg_BL": (BLUE, "B/L 平均"), "cd_B": (AQUA, "2z_B − z_B_S"), "perm3_B": (PURPLE, "三排列 B"), "perm_agg_B": (PURPLE, "K 排列 B"), "pool_vote": (GRAY, "固定池投票"), "pool_mean": (GRAY, "固定池均值"), "L": (DARK, "L"), "RR": (DARK, "RR"), "debias_B": ("#5a8f29", "去偏 B"), "abl_plus_2seg": ("#b0413e", "+Δ2S&Δ2M（诊断）")}
    for j, (t, s) in enumerate(S.items()):
        ax = axes[0, j]; accB = s["methods"]["B"]["acc_item"]
        for m, (col, lab) in show.items():
            if m not in s["methods"]: continue
            v = s["methods"][m]; cost = v.get("cost") or {}; lat = cost.get("est_latency_ms_from_TFO03"); 
            if lat is None: continue
            d = v["acc_item"] - accB; ax.scatter(lat, d, color=col, s=45, zorder=5); k_ = list(show).index(m); ax.annotate(lab, (lat, d), textcoords="offset points", xytext=(5, 4 if k_ % 2 == 0 else -9), fontsize=7.5)
        latB = (s["methods"]["B"].get("cost") or {}).get("est_latency_ms_from_TFO03"); ax.axhline(0, color=DARK, lw=1); 
        if latB: ax.axvline(latB, color=GRAY, lw=1, ls=":")
        ax.set_xlabel("估算每行延迟 ms（TFO-03 实测前向均值之和）"); ax.set_ylabel("相对 B 的逐题 ΔAcc (pp)"); ax.set_title(f"{NAME[t]}：收益–成本（oracle B∪L 增益 {s['oracle_BL_acc_item']-accB:+.2f}）")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f5_gain_cost.png"), dpi=150); plt.close(fig)

if __name__ == "__main__":
    for f in [f1, f2, f3, f4, f5]:
        try: f(); print("ok", f.__name__)
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAIL", f.__name__, repr(e))
