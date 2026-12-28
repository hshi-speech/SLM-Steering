"""Figures for TFO-05. figs/f1_delta.png (all variants vs B with CI, perm3 bar), f2_debias.png (raw vs debiased), f3_subset.png (silence-wrong subset), f4_cost.png"""
import sys, os, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo5.common import CFG, ROOT
plt.rcParams.update({"font.family": ["Noto Sans CJK SC", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#bbbbbb", "axes.titlesize": 11})
BLUE, ORANGE, AQUA, GRAY, YELLOW, PURPLE, DARK, GREEN = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#f2a600", "#8e6cc7", "#333333", "#5a8f29"
NAME = {"omni3b": "Omni-3B", "q2a_instruct": "Qwen2-Audio-7B", "voxtral": "Voxtral-Mini-3B"}; TAGS = CFG["models_run_order"]; FIG = os.path.join(ROOT, "figs"); os.makedirs(FIG, exist_ok=True)
FAM = [("MATA", ["mata_main", "mata_a005", "mata_a02", "mata_lit", "mata_sil"], ORANGE), ("AAD", ["aad_a05", "aad_a10"], AQUA), ("TCD", ["tcd_main", "tcd_W8", "tcd_W30", "tcd_nogate", "tcd_signed", "blur_only"], PURPLE),
       ("VTI-audio", ["vti_enc_a05_p075", "vti_enc_a02_p075", "vti_enc_a01_p075", "vti_enc_a10_p075", "vti_enc_a05_p050", "vti_proj_a05_p075", "vti_proj_a02_p075"], BLUE), ("crop", ["crop_XC_rel", "crop_C_rel", "crop_C_rand"], GREEN), ("sink", ["sink_neutralize", "sink_enc_last", "sink_enc_all"], YELLOW),
       ("prompt", ["prompt_vote5", "prompt_mean5", "prompt_elim", "prompt_acoustic", "prompt_counterfactual", "prompt_P3"], GRAY)]
LAB = {"mata_main": "MATA α=0.1 中间层", "mata_a005": "MATA α=0.05", "mata_a02": "MATA α=0.2", "mata_lit": "MATA 第 10–20 层", "mata_sil": "MATA 静音输入（对 B_S）", "aad_a05": "AAD α=0.5", "aad_a10": "AAD α=1.0", "tcd_main": "TCD 论文默认", "tcd_W8": "TCD W=8 ms", "tcd_W30": "TCD W=30 ms", "tcd_nogate": "TCD 无门控", "tcd_signed": "TCD 有符号差", "blur_only": "仅模糊音频",
       "vti_enc_a05_p075": "VTI 编码器 α=0.5", "vti_enc_a02_p075": "VTI 编码器 α=0.2", "vti_enc_a10_p075": "VTI 编码器 α=1.0", "vti_enc_a05_p050": "VTI 编码器 α=0.5 遮蔽 0.5", "vti_proj_a05_p075": "VTI 投影层 α=0.5", "vti_proj_a02_p075": "VTI 投影层 α=0.2",
       "vti_enc_a01_p075": "VTI 编码器 α=0.1（事后）",
       "crop_XC_rel": "裁剪 X Q Xcrop Q O", "crop_C_rel": "仅裁剪段", "crop_C_rand": "随机裁剪段", "sink_neutralize": "sink 中和（LLM 输入）", "sink_enc_last": "sink 中和·编码器末层（事后）", "sink_enc_all": "sink 中和·编码器逐层（事后）", "prompt_vote5": "5 提示程序投票", "prompt_mean5": "5 提示程序均值", "prompt_elim": "提示：排除法", "prompt_acoustic": "提示：声学专家", "prompt_counterfactual": "提示：反事实", "prompt_P3": "提示：P3"}
def J(t):
    p = os.path.join(ROOT, "results", f"score_{t}.json"); return json.load(open(p)) if os.path.exists(p) else None

def f1():
    S = {t: J(t) for t in TAGS}; S = {t: s for t, s in S.items() if s}
    if not S: return
    fig, axes = plt.subplots(1, len(S), figsize=(6.2 * len(S), 9.5), squeeze=False)
    for j, (t, s) in enumerate(S.items()):
        ax = axes[0, j]; y = 0; ticks = []; labels = []
        for fam, vs, col in FAM:
            for v in vs:
                r = s["variants"].get(v)
                if not r: continue
                ax.barh(y, r["delta_vs_B"], color=col, height=0.6, alpha=0.9); ax.errorbar(r["delta_vs_B"], y, xerr=[[r["delta_vs_B"] - r["ci95"][0]], [r["ci95"][1] - r["delta_vs_B"]]], fmt="none", ecolor=DARK, elinewidth=1, capsize=2)
                ax.scatter(r["delta_debiased"], y, marker="|", s=90, color=DARK, zorder=5)
                ticks.append(y); labels.append(LAB.get(v, v) + (" vs B_S" if v == "mata_sil" else "")); y += 1
            y += 0.6
        bars = s.get("bars_TFO04", {})
        if "perm3_B" in bars: ax.axvline(bars["perm3_B"]["delta_vs_B"], color=DARK, lw=1.2, ls="--", label=f"三排列 B 聚合 {bars['perm3_B']['delta_vs_B']:+.2f}")
        if "debias_B" in bars: ax.axvline(bars["debias_B"]["delta_vs_B"], color=GRAY, lw=1.2, ls=":", label=f"去偏 B {bars['debias_B']['delta_vs_B']:+.2f}")
        ax.axvline(0, color=DARK, lw=1); ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis(); ax.set_xlabel("相对 B 的逐题 ΔAcc (pp)；竖线 = 去偏后的 Δ"); ax.set_title(f"{NAME[t]}：B = {s['B']['acc_item']:.2f}"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f1_delta.png"), dpi=150); plt.close(fig)

def f2():
    S = {t: J(t) for t in TAGS}; S = {t: s for t, s in S.items() if s}
    if not S: return
    fig, axes = plt.subplots(1, len(S), figsize=(5 * len(S), 4.8), squeeze=False)
    for j, (t, s) in enumerate(S.items()):
        ax = axes[0, j]
        for fam, vs, col in FAM:
            xs = [s["variants"][v]["delta_vs_B"] for v in vs if v in s["variants"] and v != "mata_sil"]; ys = [s["variants"][v]["delta_debiased"] for v in vs if v in s["variants"] and v != "mata_sil"]
            if xs: ax.scatter(xs, ys, color=col, s=40, label=fam, zorder=5)
        lim = max([abs(v["delta_vs_B"]) for v in s["variants"].values()] + [abs(v["delta_debiased"]) for v in s["variants"].values()] + [1]) * 1.1
        ax.plot([-lim, lim], [-lim, lim], color=GRAY, lw=1, ls="--"); ax.axhline(0, color=DARK, lw=0.8); ax.axvline(0, color=DARK, lw=0.8); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xlabel("原始 Δ vs B (pp)"); ax.set_ylabel("静音先验去偏后 Δ vs 去偏 B (pp)"); ax.set_title(f"{NAME[t]}：增益有多少是字母先验？")
        if j == 0: ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f2_debias.png"), dpi=150); plt.close(fig)

def f3():
    S = {t: J(t) for t in TAGS}; S = {t: s for t, s in S.items() if s}
    if not S: return
    mains = ["mata_main", "aad_a10", "tcd_main", "vti_enc_a05_p075", "crop_XC_rel", "sink_neutralize", "prompt_vote5"]
    fig, axes = plt.subplots(1, len(S), figsize=(5.2 * len(S), 4.6), squeeze=False)
    for j, (t, s) in enumerate(S.items()):
        ax = axes[0, j]; vs = [v for v in mains if v in s["variants"]]; x = np.arange(len(vs)); w = 0.27
        ax.bar(x - w, [s["variants"][v]["delta_vs_B"] for v in vs], w, color=BLUE, label="全部题")
        ax.bar(x, [s["variants"][v]["delta_sw_r0"] for v in vs], w, color=ORANGE, label=f"静音答错子集 r=0（{s['B']['n_sw_r0']} 题）")
        ax.bar(x + w, [s["variants"][v]["delta_sw_stable"] for v in vs], w, color=YELLOW, label=f"所有旋转静音都错（{s['B']['n_sw_stable']} 题）")
        ax.axhline(0, color=DARK, lw=1); ax.set_xticks(x); ax.set_xticklabels([LAB.get(v, v) for v in vs], fontsize=7.5, rotation=25, ha="right"); ax.set_ylabel("Δ vs B (pp)"); ax.set_title(f"{NAME[t]}：主变体在必听子集上")
        if j == 0: ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f3_subset.png"), dpi=150); plt.close(fig)

def f4():
    S = {t: J(t) for t in TAGS}; S = {t: s for t, s in S.items() if s}
    if not S: return
    fig, axes = plt.subplots(1, len(S), figsize=(5.2 * len(S), 4.6), squeeze=False)
    for j, (t, s) in enumerate(S.items()):
        ax = axes[0, j]; baseB = (s["variants"].get("B_eager", {}).get("cost") or {}).get("ms_per_row"); ann = []
        for fam, vs, col in FAM:
            for v in vs:
                r = s["variants"].get(v)
                if not r or v == "mata_sil": continue
                c = r.get("cost") or {}; ms = c.get("ms_per_row"); fw = c.get("forwards", 1)
                if ms is None:
                    ms = (baseB or 40) * (fw if isinstance(fw, (int, float)) else 3)
                ax.scatter(ms, r["delta_vs_B"], color=col, s=36, zorder=5)
                if v in ("mata_main", "aad_a10", "tcd_main", "vti_enc_a05_p075", "crop_XC_rel", "sink_neutralize", "prompt_vote5"): ann.append((ms, r["delta_vs_B"], LAB[v], 7))
        bars = s.get("bars_TFO04", {})
        for k, col, lab in [("perm3_B", DARK, "三排列 B"), ("debias_B", GRAY, "去偏 B")]:
            if k in bars and bars[k]["cost"] and bars[k]["cost"].get("est_latency_ms_from_TFO03"): ax.scatter(bars[k]["cost"]["est_latency_ms_from_TFO03"], bars[k]["delta_vs_B"], color=col, marker="*", s=120, zorder=6); ann.append((bars[k]["cost"]["est_latency_ms_from_TFO03"], bars[k]["delta_vs_B"], lab, 7.5))
        # labels: stagger vertically so that points in the crowded |Δ| < 1.5 band stay legible
        ann.sort(key=lambda a: (a[0], a[1])); last_x = None; k_ = 0
        for x_, y_, lab, fs in ann:
            k_ = k_ + 1 if (last_x is not None and abs(x_ - last_x) < 25) else 0; last_x = x_
            ax.annotate(lab, (x_, y_), textcoords="offset points", xytext=(5, 4 + 9 * k_), fontsize=fs, arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.5) if k_ else None)
        lo = min([r["delta_vs_B"] for r in s["variants"].values()] + [-1]); ax.set_ylim(max(lo - 1, -25), max([r["delta_vs_B"] for r in s["variants"].values()] + [1.5]) + 2.5)
        ax.axhline(0, color=DARK, lw=1); ax.set_xlabel("估算每行延迟 ms（eager 捕获运行偏慢；离线组合按前向数估）"); ax.set_ylabel("Δ vs B (pp)"); ax.set_title(f"{NAME[t]}：收益–成本")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f4_cost.png"), dpi=150); plt.close(fig)

def f5():
    """Encoder sink diagnostic: per-layer max/median norm ratio (log) and % of clips with outlier frames, one line per model."""
    S = {t: J(t) for t in TAGS}; S = {t: s for t, s in S.items() if s and s.get("enc_sink_diag")}
    if not S: return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2)); cols = {"omni3b": BLUE, "q2a_instruct": ORANGE, "voxtral": AQUA}
    for t, s in S.items():
        d = s["enc_sink_diag"]; L_ = d["enc_layers"]; x = np.arange(L_) + 1
        axes[0].plot(x, [l["max_over_median_mean"] for l in d["layers"]], color=cols[t], lw=2, label=NAME[t]); axes[1].plot(x, [l["rows_with_outliers_pct"] for l in d["layers"]], color=cols[t], lw=2, label=NAME[t])
        axes[0].annotate(NAME[t], (x[-1], d["layers"][-1]["max_over_median_mean"]), textcoords="offset points", xytext=(4, 0), fontsize=8, color=cols[t], va="center")
    axes[0].set_yscale("log"); axes[0].axhline(5, color=GRAY, lw=1, ls=":"); axes[0].set_xlabel("音频编码器层"); axes[0].set_ylabel("帧范数 最大 / 中位数（题均）"); axes[0].set_title("巨量激活帧出现在哪一层")
    axes[1].set_xlabel("音频编码器层"); axes[1].set_ylabel("含离群帧（> 5× 中位数）的题 %"); axes[1].set_title("有多少题出现"); axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "f5_enc_sink.png"), dpi=150); plt.close(fig)

if __name__ == "__main__":
    for f in [f1, f2, f3, f4, f5]:
        try: f(); print("ok", f.__name__)
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAIL", f.__name__, repr(e))
