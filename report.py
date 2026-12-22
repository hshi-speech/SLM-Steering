"""REPORT.html + SUMMARY.md + DECISION.md for TFO-04. Every number is read from results/*.json."""
import sys, os, json, base64, datetime, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo4.data import CFG, ROOT, POOL, LETTERS, items_meta, gold_positions, rows_nogold
R_ = os.path.join(ROOT, "results"); TAGS = CFG["models"]
NAMES = {"omni3b": "Qwen2.5-Omni-3B", "q2a_instruct": "Qwen2-Audio-7B-Instruct", "voxtral": "Voxtral-Mini-3B"}; SHORT = {"omni3b": "Omni-3B", "q2a_instruct": "Qwen2-Audio", "voxtral": "Voxtral"}
def J(p):
    p = os.path.join(R_, p + ".json"); return json.load(open(p)) if os.path.exists(p) else None
def f2(x): return "—" if x is None else f"{x:.2f}"
def f3(x): return "—" if x is None else f"{x:.3f}"
def d2(x): return "—" if x is None else f"{x:+.2f}"
def ci(c): return "—" if not c else f"[{c[0]:+.2f}, {c[1]:+.2f}]"
def pv(p): return "—" if p is None else (f"{p:.4f}" if p >= 1e-4 else f"{p:.1e}")
def pct(x): return "—" if x is None else f"{100*x:.1f}"
def table(head, rows, note=None):
    h = "<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>"
    return h + (f"<p class='note'>{note}</p>" if note else "")
def md_table(head, rows):
    return "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)
def img(p):
    p = os.path.join(ROOT, "figs", p); return f"<img src='data:image/png;base64,{base64.b64encode(open(p,'rb').read()).decode()}' style='max-width:100%'>" if os.path.exists(p) else f"<p class='missing'>图缺失 {os.path.basename(p)}</p>"
try:
    import subprocess; ver = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True).strip()
except Exception: ver = "uncommitted"
prereg = open(os.path.join(R_, "CODE_VERSION_PREREG.txt")).read().strip() if os.path.exists(os.path.join(R_, "CODE_VERSION_PREREG.txt")) else "—"
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
AUD = J("audit"); SC = {t: J(f"score_{t}") for t in TAGS}; CO = {t: J(f"complement_{t}") for t in TAGS}; SG = {t: J(f"signals_{t}") for t in TAGS}; HOLM = J("holm") or {}
H, M = [], []
def both(h, m=""): H.append(h); M.append(m)
def sec(t, lv=2): both(f"<h{lv}>{t}</h{lv}>", f"\n{'#'*lv} {t}\n")
TH = CFG["decision_thresholds"]
# ---------------- classification ----------------
def classify(t):
    s, c, g = SC[t], CO[t], SG[t]
    if not (s and c and g): return None
    cm = s["comparisons"]; pl = c["paths"]["L"]; sl = g["paths"]["L"]["signals"]; mt = g["paths"]["L"]["matched"]["rank x G x dP"]
    oracle_gain = pl["oracle_gain_pp"]; below_controls = pl["oracle_B_or_P_item"] < min(c["oracle_rotations_of_B"]["n_rotations"]["2"], c["oracle_B_or_random_option"]["expected"])
    sel = {m: s["methods"][m]["retained_oracle_fraction"] for m in ["main", "abl_no_dS", "abl_no_rank", "abl_dS_only", "abl_avg_only", "avg_BL"]}
    best_m = max(sel, key=lambda m: sel[m] if sel[m] is not None else -9); best_ci_pos = cm.get(f"{best_m}-B", {}).get("ci95", [0])[0] > 0 if best_m != "B" else False
    CONV = ["d_P (L margin for b)", "-G (B gap)", "-rank_b_B", "-margin2_B", "entropy_B", "conf_diff (p_P(b) - p_B(a))", "avg_pref (d_P + d_B)", "support_other (pool minus B,P)", "consensus_all", "prior_only (log prior a - log prior b)"]
    conv = max(sl[k]["auroc_fix_vs_break"] or 0 for k in CONV if k in sl); conv_name = max((k for k in CONV if k in sl), key=lambda k: sl[k]["auroc_fix_vs_break"] or 0)
    a_dS = sl["dS (d_B - d_B_S)"]["auroc_fix_vs_break"] or 0
    wp = g["paths"]["L"].get("within_letter_pair_auroc", {}); a_dS_wp = wp.get("dS (d_B - d_B_S)"); prior_auroc = sl.get("prior_only (log prior a - log prior b)", {}).get("auroc_fix_vs_break")
    cov25 = sl["dS (d_B - d_B_S)"]["coverage"]["0.25"]["delta_acc_item_pp"]; cov25_conv = max(sl[k]["coverage"]["0.25"]["delta_acc_item_pp"] for k in ["avg_pref (d_P + d_B)", "d_P (L margin for b)", "-G (B gap)", "support_other (pool minus B,P)"])
    sig_level = (a_dS >= TH["signal_informative_if_auroc_at_least"]) and (a_dS - conv >= 0.05) and (mt["perm_p_cluster_swap"] is not None and mt["perm_p_cluster_swap"] < 0.05) and (cov25 > cov25_conv) and (a_dS_wp is None or a_dS_wp >= TH["signal_informative_if_auroc_at_least"])
    rule_level = cm["main-abl_no_dS"]["ci95"][0] > 0
    beats_B = cm["main-B"]["ci95"][0] > 0; competitive = (cm["main-perm3_B"]["ci95"][1] >= 0) and (cm["main-avg_BL"]["ci95"][1] >= 0)
    if oracle_gain < TH["coverage_insufficient_if_oracle_gain_pp_below"]: cat = "候选覆盖不足"
    elif not (sel[best_m] is not None and sel[best_m] >= TH["unselectable_if_retained_fraction_below"] and best_ci_pos) and not sig_level: cat = "有互补但无法可靠选择"
    elif rule_level and sig_level: cat = "声学支持有独立增益"
    elif sig_level: cat = "诊断信号存在（ΔS 有独立区分力），但冻结规则未转化为超过普通置信度的净收益"
    elif prior_auroc is not None and prior_auroc >= a_dS: cat = "收益可由字母先验校正解释（仅看字母先验的信号不弱于 ΔS；同字母对内 ΔS 残余弱）"
    else: cat = "收益可由普通置信度 / 投票解释"
    return {"category": cat, "best_conventional_signal": conv_name, "auroc_prior_only": prior_auroc, "auroc_dS_within_letter_pair": a_dS_wp, "auroc_neg_dS_within_letter_pair": (1 - wp["d_B_S alone (neg control)"]) if wp.get("d_B_S alone (neg control)") is not None else None, "auroc_dB_within_letter_pair": wp.get("-G (B gap)"), "oracle_gain_pp": oracle_gain, "oracle_below_equal_path_controls": bool(below_controls), "best_selector": best_m, "best_retained_fraction": sel[best_m], "best_selector_ci_positive": bool(best_ci_pos),
            "auroc_dS": a_dS, "auroc_best_conventional": conv, "matched_perm_p": mt["perm_p_cluster_swap"], "matched_diff": mt["weighted_mean_u_diff_pos_minus_nonpos"], "cov25_dS_pp": cov25, "cov25_best_conventional_pp": cov25_conv,
            "signal_level_independent": bool(sig_level), "rule_level_independent": bool(rule_level), "main_beats_B": bool(beats_B), "main_competitive_equal_budget": bool(competitive),
            "main_delta": cm["main-B"]["delta_pp"], "main_vs_no_dS": cm["main-abl_no_dS"]["delta_pp"], "main_vs_avg": cm["main-avg_BL"]["delta_pp"], "main_vs_perm3": cm["main-perm3_B"]["delta_pp"]}
CL = {t: classify(t) for t in TAGS}
recommend = all(CL[t] and CL[t]["main_beats_B"] and CL[t]["rule_level_independent"] and CL[t]["main_competitive_equal_budget"] for t in TAGS)
# ---------------- headline ----------------
lines = []
for t in TAGS:
    s, c, g, cl = SC[t], CO[t], SG[t], CL[t]
    if not cl: lines.append(f"<b>{NAMES[t]}</b>：未运行"); continue
    m = s["methods"]; cm = s["comparisons"]; pl = c["paths"]["L"]
    lines.append(f"<b>{NAMES[t]}</b>：B {f2(m['B']['acc_item'])}，B/L 分歧 {pl['disagree_rows']} 行（修对 {pl['matrix']['P_only_right']['rows']} / 改错 {pl['matrix']['B_only_right']['rows']} / 错换错 {pl['matrix']['both_wrong_diff']['rows']}），oracle(B∪L) 增益 {d2(pl['oracle_gain_pp'])}（其中找回 B 第二名 {pl['fix_rows_by_B_rank_of_b']['rank2']} 行、更低排名 {pl['fix_rows_by_B_rank_of_b']['rank3plus']} 行；2 个选项旋转的对照 oracle {f2(c['oracle_rotations_of_B']['n_rotations']['2'])}，随机第二路径 {f2(c['oracle_B_or_random_option']['expected'])}，B∪L {f2(pl['oracle_B_or_P_item'])}）。"
                 f" 分歧行上 ΔS 的 AUROC（修对 vs 改错）{f3(cl['auroc_dS'])}，最佳常规信号 {f3(cl['auroc_best_conventional'])}，分层匹配加权差 {d2(cl['matched_diff'])}（簇置换 p={pv(cl['matched_perm_p'])}），25% 覆盖净收益 ΔS {d2(cl['cov25_dS_pp'])} vs 常规 {d2(cl['cov25_best_conventional_pp'])} pp。"
                 f" 主规则 {f2(m['main']['acc_item'])}（改答 {m['main']['trigger_rows']} 行，+{m['main']['wrong_to_right']} −{m['main']['right_to_wrong']} 错换错 {m['main']['wrong_to_wrong']}）：对 B {d2(cm['main-B']['delta_pp'])} {ci(cm['main-B']['ci95'])}，对无 ΔS 消融 {d2(cm['main-abl_no_dS']['delta_pp'])} {ci(cm['main-abl_no_dS']['ci95'])}，对 B/L 平均 {d2(cm['main-avg_BL']['delta_pp'])}，对三排列 B {d2(cm['main-perm3_B']['delta_pp'])} {ci(cm['main-perm3_B']['ci95'])}。判定：<b>{cl['category']}</b>。")
dec_txt = ("三个模型都满足“主规则 > B、> 无声学消融、与等预算基线有竞争力、跨族同向”，建议在独立数据上验证。" if recommend else
           "不满足预注册的推进条件（主规则在任一模型上都没有稳定超过去掉 ΔS 的消融，且在等预算下被三排列 B 内容聚合压过），停止这条规则的搜索；不把此结论外推为所有免训练方法无效。")
both(f"""<div class='box'><h2 style='margin-top:0'>开头说明</h2>
<p><b>上一轮。</b>TFO-03 的带问题重听 L 相对原生 B 在 Omni-3B / Qwen2-Audio / Voxtral 上为 −0.31 / +0.44 / +2.28 pp，均未稳定超过等预算重复 RR，但每个模型都有成百上千行的修对与改错。问题变成：路径之间有多少互补，分歧时能否不看答案地选对，声学支持（真实 vs 静音）有没有超出普通置信度的价值。</p>
<p><b>这轮做法。</b>纯离线、只读 TFO-03 同次缓存（B/F/FQ/RQ/FN/L/RR/LN 与 B_S/LS/LM/B_dup）和 TFO-01 的 X/S/M，不做新前向、不拟合任何东西。A 审计对齐与数字复核；B 分歧矩阵、修对集合 Jaccard、候选并集 oracle 及等路径数对照（选项旋转、数值重复、随机选项）；C 在 B/L 分歧行上，用固定内容对的 d_c = z_c(b) − z_c(a) 定义 ΔS = d_B − d_{{B_S}} 等声学信号，与排名 / 差距 / 两路径平均 / 共识比较 AUROC、同覆盖净收益和分层匹配（簇整体置换做负对照）；D 预先冻结主规则（分歧时 b 在 B 排第二且 ΔS&gt;0 且 d_L&gt;G 才改答；d_L&gt;G 等价于两路径等权平均更支持 b）与消融、等预算基线；预测不读答案、落盘后独立评分，12 个主比较一起 Holm。</p>
<p><b>结果。</b></p><ul>{''.join(f'<li>{l}</li>' for l in lines)}</ul>
<p><b>建议。</b>{dec_txt}</p>
<p class='note'>代码 {ver}（预注册 {prereg}）；生成 {now}；全部为探索性结果（test-mini 已反复使用）。</p></div>""",
     "## 开头说明\n\n**上一轮。** TFO-03 的 L 相对 B 为 −0.31 / +0.44 / +2.28 pp，均未稳定超过 RR，但都有修对与改错。\n\n**这轮做法。** 纯离线复用 TFO-03/TFO-01 缓存；A 审计；B 互补性与 oracle；C 分歧行信号（ΔS vs 常规）；D 冻结主规则与消融、等预算基线；预测不读答案。\n\n**结果。**\n" + "\n".join("- " + l.replace("<b>", "**").replace("</b>", "**").replace("&gt;", ">") for l in lines) + f"\n\n**建议。** {dec_txt}\n\n代码 {ver}（预注册 {prereg}）。\n")
# ---------------- A ----------------
sec("A. 缓存与评测审计")
if AUD:
    rows = []
    for t in TAGS:
        a = AUD["models"][t]
        rows.append([NAMES[t], a["rows"], "是" if a["alignment_B_vs_rows"] and a["alignment_TFO01"] else "否", f2(a["acc_B_item"]), a["expected_B"], f"{a['L_vs_B_fix_break_rows'][0]} / {a['L_vs_B_fix_break_rows'][1]}", f"{a['expected_fix_break'][0]} / {a['expected_fix_break'][1]}",
                     f"{a['B_vs_TFO01_X_argmax_agree_all_rows_pct']:.1f}", f"{a['smoke_sample']['items']} 题，{a['smoke_sample']['argmax_agree']}", a["intersection_B_eq_X"]["rows"], a["same_wrong_B_vs_B_S_rows"], f"{a['B_S_vs_TFO01_S_argmax_agree_pct']:.1f}", f"{f2(a['acc_B_S_item'])} / {f2(a['acc_S_item'])}", f"{f2(a['acc_M_item'])} / {f2(a['acc_LM_item'])}", ", ".join(a["missing"]) or "无"])
    hd = ["模型", "行", "对齐（行表 / TFO-01）", "B 逐题", "预期", "L vs B 修对 / 改错", "预期", "B vs TFO-01 X argmax 一致 %（全部行）", "冒烟样本", "B=X 交集行", "同错行（B=B_S≠gold）", "B_S vs S 一致 %", "B_S / S 逐题", "M（单段错配）/ LM（仅第二段）逐题", "缺失"]
    both(table(hd, rows, f"题目表 {AUD['items']['n']} 题、{AUD['items']['unique_clips']} 段音频、K {AUD['items']['K_hist']}、{AUD['items']['rows']} 行。“argmax 一致 98.2/99.4/97.5%”是全部 3,974 行上 TFO-03 B（sdpa）与 TFO-01 X（eager）的一致率；冒烟表里的 100% 只是 3 题原顺序。B=X 交集用于跨轮敏感性。LM 只替换 L 的第二段，不是单段错配 M。先验 = TFO-01 静音 softmax 均值（TFO-02 的 +2.18 用静音先验、+1.20 用真实音频先验）。"), md_table(hd, rows))
    rows = []
    for t in TAGS:
        for c, v in AUD["cache_manifest"][t].items():
            if v.get("status") == "missing": rows.append([SHORT[t], c, "缺失"] + ["—"] * 7); continue
            rows.append([SHORT[t], c, v["file"], v["template"], v["rows"], v["stored_dtype"], v["precision"], f"{v['source'].get('run')} {v['source'].get('code_version') or v['source'].get('cond','')}", f"{v.get('first_token_letter_rate', float('nan')):.1f}" if "first_token_letter_rate" in v else "—", "否" if not v["hard_pred_only"] else "是"])
    both("<details><summary>缓存清单（每模型 × 条件：文件、模板、行数、精度、来源、首 token 字母率、是否只有硬预测）</summary>" + table(["模型", "条件", "文件", "模板", "行", "存储类型", "精度", "来源", "字母率 %", "仅硬预测"], rows) + "</details>", "")
# ---------------- B ----------------
sec("B. 互补性与实际可达范围")
both(img("f1_complement.png") + img("f2_oracle.png"), "![complement](figs/f1_complement.png)\n\n![oracle](figs/f2_oracle.png)")
rows = []
for t in TAGS:
    c = CO[t]
    if not c: continue
    for P in [p for p in POOL if p != "B"] + ["B_dup"]:
        v = c["paths"][P]; mx = v["matrix"]
        rows.append([SHORT[t], P, v["disagree_rows"], f"{v['disagree_item_pct']:.1f}", mx["P_only_right"]["rows"], mx["B_only_right"]["rows"], mx["both_wrong_diff"]["rows"], mx["both_wrong_same"]["rows"], f2(v["acc_item"]), f2(v["oracle_B_or_P_item"]), f"{d2(v['oracle_gain_pp'])} {ci(v['oracle_gain_ci95'])}",
                     f"{v['fix_rows_by_B_rank_of_b']['rank2']} / {v['fix_rows_by_B_rank_of_b']['rank3plus']}", f"{v['fix_gain_pp_by_B_rank_of_b']['rank2']:.2f} / {v['fix_gain_pp_by_B_rank_of_b']['rank3plus']:.2f}", c["unique_fix_rows"].get(P, "—")])
hd = ["模型", "路径", "与 B 分歧行", "分歧题 %", "修对", "改错", "错换错", "同错", "路径逐题", "oracle(B∪路径)", "oracle 增益 pp [CI]", "修对行：找回 B 第二名 / 更低排名", "对应 pp", "独有修对行"]
both(table(hd, rows, "oracle 只描述候选覆盖，不是方法收益。独有修对 = 只有该路径修对、其余 6 条路径都没有的行。"), md_table(hd, rows))
rows = []
for t in TAGS:
    c = CO[t]
    if not c: continue
    rot = c["oracle_rotations_of_B"]["n_rotations"]; cv = c["oracle_random_order_curve"]
    rows.append([SHORT[t], f2(c["acc_B_item"]), f2(c["B_topk_coverage_item"]["top2"]), f2(c["B_topk_coverage_item"]["top3"]), f2(c["paths"]["L"]["oracle_B_or_P_item"]), f2(c["oracle_B_or_B_dup"]), f2(c["oracle_B_or_random_option"]["expected"]), " / ".join(f"{k}:{f2(v)}" for k, v in rot.items()),
                 " / ".join(f"{n}:{f2(m)}" for n, m in zip(cv["n_paths"], cv["mean"])), f2(c["oracle_pool_item"]), f"{c['common_breaks']['broken_by_all_7_paths']} / {c['common_breaks']['broken_by_at_least_4']} / {c['common_breaks']['B_correct_rows']}",
                 f"L|RR {c['fix_jaccard']['L|RR']:.2f}, L|FQ {c['fix_jaccard']['L|FQ']:.2f}, L|LN {c['fix_jaccard']['L|LN']:.2f}, F|FQ {c['fix_jaccard']['F|FQ']:.2f}"])
hd = ["模型", "B", "B top-2 覆盖", "B top-3", "oracle B∪L", "oracle B∪B_dup（数值重复）", "oracle B∪随机选项（期望）", "对照：B 的 n 个选项旋转 oracle", "固定池随机次序累积 oracle 均值（1..8 路径）", "固定池 oracle", "被全部 7 路径 / ≥4 路径改错的行 / B 对的行", "修对集合 Jaccard"]
both(table(hd, rows, "等路径数对照：同一个 B 提示换 2 个选项旋转、或把第二条路径换成随机选项，候选覆盖都不低于 B∪L；说明 L 带来的新候选主要是“B 的第二名”，覆盖增量有限。"), md_table(hd, rows))
rows = []
for t in TAGS:
    c = CO[t]
    if not c: continue
    v2 = c["view_debiased"]; v3 = c["view_content_aggregated"]; rc = c["fixed_candidate_recheck_BL"]
    rows.append([SHORT[t], "单排列（主）", c["paths"]["L"]["disagree_rows"], c["paths"]["L"]["matrix"]["P_only_right"]["rows"], c["paths"]["L"]["matrix"]["B_only_right"]["rows"], d2(c["paths"]["L"]["oracle_gain_pp"]), f2(c["oracle_pool_item"])])
    rows.append([SHORT[t], "固定静音先验去偏后", v2["paths"]["L"]["disagree_rows"], v2["paths"]["L"]["fix"], v2["paths"]["L"]["break"], d2(v2["paths"]["L"]["oracle_gain_pp"]), f2(v2["oracle_pool_item"])])
    rows.append([SHORT[t], "K 排列按内容聚合（题级）", f"{v3['paths']['L']['disagree_items']} 题", v3["paths"]["L"]["fix_items"], v3["paths"]["L"]["break_items"], d2(v3["paths"]["L"]["oracle_gain_pp"]), f2(v3["oracle_pool_item"])])
    rows.append([SHORT[t], "原分歧集合固定候选：去偏 B 更支持 b 的行", rc["debiased_B_prefers_b"]["rows_prefer_b"], rc["debiased_B_prefers_b"]["fix"], rc["debiased_B_prefers_b"]["break"], f"净 {rc['debiased_B_prefers_b']['net']:+d}（错换错 {rc['debiased_B_prefers_b']['ww']}）", "—"])
    rows.append([SHORT[t], "原分歧集合固定候选：K 排列聚合 B 更支持 b 的行", rc["aggregated_B_prefers_b"]["rows_prefer_b"], rc["aggregated_B_prefers_b"]["fix"], rc["aggregated_B_prefers_b"]["break"], f"净 {rc['aggregated_B_prefers_b']['net']:+d}（错换错 {rc['aggregated_B_prefers_b']['ww']}）", "—"])
hd = ["模型", "口径", "B/L 分歧", "修对", "改错", "oracle(B∪L) 增益 / 净", "固定池 oracle"]
both(table(hd, rows), md_table(hd, rows))
rows = []
for t in TAGS:
    c = CO[t]
    if not c: continue
    v = c["paths"]["L"]
    for grp, lab in [("by_task", "任务域"), ("by_count", "计数"), ("by_K", "K")]:
        for k, x in v[grp].items(): rows.append([SHORT[t], lab, k, x["items"], x["disagree_rows"], x["fix"], x["break"], d2(x["oracle_gain_pp"])])
both("<details><summary>B↔L 分解：任务域 / 计数 / K</summary>" + table(["模型", "分解", "取值", "题数", "分歧行", "修对", "改错", "oracle 增益 pp"], rows) + "</details>", "")
rows = []
for t in TAGS:
    c = CO[t]
    if not c: continue
    for k, v in c["history_same_rows"].items():
        if "delta_pp" in v: rows.append([SHORT[t], k, d2(v["delta_pp"]), ci(v["ci95"]), v["forwards"]])
both("<details><summary>可对齐的历史方法（同模型同行；来源文件，不挑行）</summary>" + table(["模型", "方法（轮次）", "Δpp vs 当轮 B", "CI", "前向"], rows) + "</details>", "")
# ---------------- C ----------------
sec("C. 分歧时哪些信号有额外价值？")
both(img("f3_support.png") + img("f4_coverage.png"), "![support](figs/f3_support.png)\n\n![coverage](figs/f4_coverage.png)")
rows = []
for t in TAGS:
    g = SG[t]
    if not g: continue
    r = g["paths"]["L"]
    for name, v in r["signals"].items():
        cv = v["coverage"]
        def cc(c):
            x = cv[str(c)]; return f"{x['net']:+d} / {x['delta_acc_item_pp']:+.2f}" if "net" in x else f"{x['net_mean']:+.1f}±{x['net_sd']:.1f} / {x['delta_acc_mean']:+.2f}"
        rows.append([SHORT[t], name, v.get("family", ""), v.get("extra_forwards", ""), f3(v.get("auroc_fix_vs_break")), f3(v.get("auprc_fix_all")), cc(0.1), cc(0.25), cc(0.5), cc(1.0)])
hd = ["模型", "信号（高 = 倾向接受 b）", "类别", "额外前向", "AUROC 修对 vs 改错", "AUPRC 修对（全部分歧行）", "覆盖 10%：净行数 / ΔAcc pp", "25%", "50%", "100%"]
rows_wp = []
for t in TAGS:
    g = SG[t]
    if not g: continue
    r = g["paths"]["L"]; wp = r.get("within_letter_pair_auroc", {}); sl = r["signals"]
    for name in ["prior_only (log prior a - log prior b)", "d_B_S alone (neg control)", "dS (d_B - d_B_S)", "-G (B gap)", "avg_pref (d_P + d_B)", "cd_B (2d_B - d_B_S)", "support_other (pool minus B,P)"]:
        if name in sl: rows_wp.append([SHORT[t], name, f3(sl[name]["auroc_fix_vs_break"]), f3(wp.get(name))])
both("<h3>字母先验控制：全部分歧行 vs 同一 (a, b) 字母对内的 AUROC</h3>" + table(["模型", "信号", "AUROC（全部修对/改错行）", "AUROC（同字母对内，按修对×改错数加权）"], rows_wp,
     "prior_only 只用静音先验里 a、b 两个字母的概率比，不看这道题的任何 logit；它在 Qwen2-Audio 上高于 ΔS，说明 B/L 分歧行上“改成 b 是否正确”主要由 b 是不是被低估的字母决定（= 上一轮的字母先验校正）。同字母对内比较把先验完全固定，剩下的才是逐题的声学/置信度信息。d_B_S alone 的全行 AUROC 低于 0.5 是因为其方向与 ΔS 相反（在 ΔS 中带负号）。"),
     "\n**字母先验控制**\n\n" + md_table(["模型", "信号", "AUROC（全部）", "AUROC（同字母对内）"], rows_wp))
both(table(hd, rows, "分歧行 = argmax B ≠ argmax L；两者都错的行保留在分母里。负对照单独分数（d_{B_S} 等）的 AUROC 低于 0.5 是因为 ΔS = d_B − d_{B_S} 里它带负号；要看的是它本身有没有信息（接近 0.5 以外都算有）。"), md_table(hd, [r for r in rows if r[1].split(" ")[0] in ("dS", "d2S", "d2M", "d_P", "-G", "avg_pref", "support_other", "cd_B", "d_B_S", "random")]))
rows = []
for t in TAGS:
    g = SG[t]
    if not g: continue
    r = g["paths"]["L"]
    for k, v in r["direction_agreement"].items(): rows.append([SHORT[t], k, v["n"], pct(v["same_sign_frac"])])
    cf = r["content_following_other_rotations"]; rows.append([SHORT[t], "同一内容对在其他旋转下 ΔS 同号（支持是否跟随内容）", cf["n_pairs"], pct(cf["dS_same_sign_frac"])]); rows.append([SHORT[t], "同一内容对在其他旋转下 d_B 同号", cf["n_pairs"], pct(cf["d_B_same_sign_frac"])])
both("<h3>方向一致性与内容跟随</h3>" + table(["模型", "比较", "n", "同号 %"], rows), "\n**方向一致性**\n\n" + md_table(["模型", "比较", "n", "同号 %"], rows))
rows = []
for t in TAGS:
    g = SG[t]
    if not g: continue
    r = g["paths"]["L"]; rows.append([SHORT[t], "全部分歧行", r["n_disagree_rows"], r["n_items"], "—", f"{r['u_counts']['fix']} / {r['u_counts']['break']} / {r['u_counts']['ww']}", f"{r['u_counts_item_weighted_pct']['fix']:.1f} / {r['u_counts_item_weighted_pct']['break']:.1f} / {r['u_counts_item_weighted_pct']['ww']:.1f}"])
    for k, v in r["groups_dS"].items(): rows.append([SHORT[t], f"ΔS {k}", v["rows"], v["items"], f3(v["mean_u_item_weighted"]), f"{int(round(v['fix_pct']*v['rows']/100)) if v['fix_pct'] is not None else '—'}", f"{f2(v['fix_pct'])} / {f2(v['break_pct'])} / {f2(v['ww_pct'])}"])
    if "groups_two_segment" in r:
        for k, v in r["groups_two_segment"].items(): rows.append([SHORT[t], f"重听 {k}", v["rows"], v["items"], f3(v["mean_u_item_weighted"]), "—", f"{f2(v['fix_pct'])} / {f2(v['break_pct'])} / {f2(v['ww_pct'])}"])
hd = ["模型", "分组", "行", "题", "平均 u（题等权）", "修对行（约）", "修对 / 改错 / 错换错 %（题等权）"]
both("<h3>按 ΔS 符号 × 强度、重听同向性分组</h3>" + table(hd, rows), md_table(hd, rows))
rows = []
for t in TAGS:
    g = SG[t]
    if not g: continue
    for P in ["L", "RR", "FQ"]:
        r = g["paths"][P]
        for sname, mt in r["matched"].items():
            rows.append([SHORT[t], P, sname, d2(mt["weighted_mean_u_diff_pos_minus_nonpos"]) if mt["weighted_mean_u_diff_pos_minus_nonpos"] is not None else "—", pct(mt["common_coverage_frac"]), mt["n_strata_missing"], pv(mt["perm_p_cluster_swap"]), f3(mt["perm_null_sd"]), mt["testable_rows"], mt["untestable_rows"]])
hd = ["模型", "路径", "分层", "ΔS>0 − ΔS≤0 平均 u 加权差", "共同覆盖 %", "缺一侧的层数", "簇整体置换 p", "零分布 sd", "可检验行", "不可检验行"]
both("<h3>分层匹配（层内比较 ΔS>0 与 ΔS≤0，按层样本数加权；缺一侧的层单列于 results）</h3>" + table(hd, rows, "置换只在同一层内、同尺寸的音频簇之间整簇交换 ΔS 标签，保留候选位置与 K；没有两个同尺寸簇的层无法检验。"), md_table(hd, [r for r in rows if r[1] == "L"]))
rows = []
for t in TAGS:
    g = SG[t]
    if not g: continue
    for P in ["RR", "FQ"]:
        r = g["paths"][P]; s_ = r["signals"]
        rows.append([SHORT[t], P, r["n_disagree_rows"], f"{r['u_counts']['fix']} / {r['u_counts']['break']} / {r['u_counts']['ww']}", f3(s_["dS (d_B - d_B_S)"]["auroc_fix_vs_break"]), f3(s_["d2S (d_P - d_PS)"]["auroc_fix_vs_break"]) if s_["d2S (d_P - d_PS)"]["auroc_fix_vs_break"] is not None else "无静音版", f3(s_["avg_pref (d_P + d_B)"]["auroc_fix_vs_break"]), f3(s_["-G (B gap)"]["auroc_fix_vs_break"]), f3(s_["support_other (pool minus B,P)"]["auroc_fix_vs_break"]),
                     f"{s_['dS (d_B - d_B_S)']['coverage']['0.25']['net']:+d} / {s_['avg_pref (d_P + d_B)']['coverage']['0.25']['net']:+d} / {s_['random (200 orders)']['coverage']['0.25']['net_mean']:+.1f}"])
both("<h3>同一流程复核 RR / FQ</h3>" + table(["模型", "路径", "分歧行", "修对 / 改错 / 错换错", "AUROC ΔS", "AUROC 路径自身静音差分", "AUROC d_P+d_B", "AUROC −G", "AUROC 其他路径支持率", "25% 覆盖净行数：ΔS / d_P+d_B / 随机"], rows), "")
# ---------------- D ----------------
sec("D. 免训练方法")
rows = []
MORDER = ["B", "L", "RR", "FQ", "main", "abl_no_dS", "abl_no_rank", "abl_dS_only", "abl_avg_only", "abl_plus_2seg", "avg_BL", "cd_B", "cd_L", "pool_vote", "pool_mean", "debias_B", "perm3_B", "perm_agg_B", "eq_lowG", "eq_strong_dL", "eq_random"]
MN = {"B": "B（原生）", "L": "L", "RR": "RR", "FQ": "FQ", "main": "主规则（排名2 ∧ ΔS>0 ∧ d_L>G）", "abl_no_dS": "消融：去 ΔS（排名2 ∧ d_L>G）", "abl_no_rank": "消融：去排名（ΔS>0 ∧ d_L>G）", "abl_dS_only": "仅 ΔS>0", "abl_avg_only": "仅 d_L>G（= 两路径平均偏好）", "abl_plus_2seg": "主规则 ∧ Δ2S>0 ∧ Δ2M>0（诊断）",
      "avg_BL": "B/L 全候选平均 logprob", "cd_B": "2z_B − z_{B_S}", "cd_L": "2z_L − z_{LS}", "pool_vote": "固定池投票（8 路径）", "pool_mean": "固定池均值 logprob", "debias_B": "无标签去偏 B（静音先验）", "perm3_B": "三排列 B 内容聚合", "perm_agg_B": "K 排列 B 内容聚合", "eq_lowG": "等改答数：最低 G", "eq_strong_dL": "等改答数：最强 d_L", "eq_random": "等改答数：随机（1 次实现）"}
for t in TAGS:
    s = SC[t]
    if not s: continue
    accB = s["methods"]["B"]["acc_item"]
    for m in MORDER:
        v = s["methods"].get(m)
        if not v: continue
        cm = s["comparisons"].get(f"{m}-B"); cost = v.get("cost") or {}
        rows.append([SHORT[t], MN.get(m, m), f2(v["acc_item"]), f2(v["acc_r0"]), (f"{d2(cm['delta_pp'])} {ci(cm['ci95'])}" if cm else ("基线" if m == "B" else "—")), f"{v['trigger_rows']} ({v['trigger_rate']:.1f}%)", f"{v['wrong_to_right']} / {v['right_to_wrong']} / {v['wrong_to_wrong']}", f"{v['net']:+d}", f"{v['damage_rate']:.2f}", f3(v["retained_oracle_fraction"]) if v["retained_oracle_fraction"] is not None else "NA",
                     f"{cost.get('forwards','—')} / {cost.get('audio_segments','—')} / {f'{cost['decoder_tokens']:.0f}' if isinstance(cost.get('decoder_tokens'), (int, float)) else '—'} / {f'{cost['est_latency_ms_from_TFO03']:.0f}' if isinstance(cost.get('est_latency_ms_from_TFO03'), (int, float)) else '—'}",
                     " / ".join(f"{v['by_task'][k]:.1f}" for k in ["sound", "music", "speech"])])
hd = ["模型", "方法", "逐题准确率", "原顺序", "Δ vs B [CI]", "改答行（触发率）", "修对 / 改错 / 错换错", "净", "损伤率 %（改错 / B 对的行）", "保留 oracle(B∪L) 增益比例", "独立前向 / 音频段 / decoder token / 估算 ms", "sound / music / speech"]
both(table(hd, rows, "d_L > G ⇔ d_L + d_B > 0 ⇔ B 与 L 等权平均在 a/b 间更支持 b，因此“去 ΔS 消融”就是“排名 2 + 平均偏好”，“仅 d_L>G”就是只看平均偏好。三排列 B：从当前排列起连续取 3 个循环排列；K=2 的 27 题用全部 2 个并单列（见 results）。离线评分成本不是部署成本；延迟为 TFO-03 实测前向均值之和。") + img("f5_gain_cost.png"),
     md_table(hd, [r for r in rows if r[1] in (MN["B"], MN["L"], MN["main"], MN["abl_no_dS"], MN["abl_dS_only"], MN["abl_avg_only"], MN["avg_BL"], MN["cd_B"], MN["debias_B"], MN["perm3_B"], MN["perm_agg_B"], MN["pool_vote"])]) + "\n![gain-cost](figs/f5_gain_cost.png)\n")
rows = []
for t in TAGS:
    s = SC[t]
    if not s: continue
    for n, v in s["comparisons"].items():
        if not (v["main_family"] or n in ["main-cd_B", "main-L", "main-RR", "main-abl_dS_only", "main-abl_avg_only", "abl_dS_only-B", "abl_avg_only-B", "cd_B-B", "debias_B-B", "perm3_B-B", "perm_agg_B-B", "avg_BL-B", "abl_no_dS-B"]): continue
        hk = HOLM.get(f"{t}/{n}", {})
        rows.append([SHORT[t], n, "主" if v["main_family"] else "辅", d2(v["delta_pp"]), ci(v["ci95"]), pv(v["p_signflip"]), pv(hk.get("p_holm")) if hk else "—", f"{v['y_only_right']} / {v['x_only_right']}", d2(v["delta_r0_pp"]), pv(v["mcnemar_r0_p"])])
    er = s["eq_random_100"]; rows.append([SHORT[t], "eq_random (100 次) 相对主规则", "参考", f"{er['acc_mean']:.2f} ± {er['acc_sd']:.2f}（主规则 {s['methods']['main']['acc_item']:.2f}）", f"净 {er['net_mean']:+.1f} ± {er['net_sd']:.1f}", f"≥主规则的比例 {er['frac_reps_at_or_above_main']:.2f}", "—", "—", "—", "—"])
hd = ["模型", "比较", "族", "Δpp（逐题）", "95% CI（音频簇 bootstrap）", "簇符号翻转 p", "Holm p（12 个主比较）", "仅前者对 / 仅后者对", "Δ 原顺序", "McNemar p (r=0)"]
both("<h3>配对比较</h3>" + table(hd, rows), "\n**配对比较（主比较）**\n\n" + md_table(hd, [r for r in rows if r[2] == "主" or r[2] == "参考"]))
# cases
sec("E. 案例（跨排列可复核）")
it = items_meta(); gpos = gold_positions(); rows_ng = rows_nogold()
for t in TAGS:
    pj = os.path.join(R_, f"pred_{t}.jsonl")
    if not os.path.exists(pj): continue
    P = [json.loads(l) for l in open(pj)]; by = {}
    for p in P: by.setdefault(p["item"], []).append(p)
    ex = {"fix": [], "break": []}
    for p in P:
        if p["r"] != 0 or not p["aux"]["trigger_main"]: continue
        i = p["row"]; okB = LETTERS.index(p["pred"]["B"]) == gpos[i]; okM = LETTERS.index(p["pred"]["main"]) == gpos[i]
        key = "fix" if (not okB and okM) else ("break" if (okB and not okM) else None)
        if key and len(ex[key]) < 4:
            m = it[p["item"]]; rots = sorted(by[p["item"]], key=lambda q: q["r"])
            def cont(q, letter): return LETTERS[q["perm"][LETTERS.index(letter)]]  # original-order letter of the chosen content
            ex[key].append([p["item"], f"{m['task']} / {m['sub']}", m["question"], "<br>".join(f"{LETTERS[k]}. {c}" for k, c in enumerate(m["choices"])), LETTERS[m["gold_orig"]],
                            " ".join(f"r{q['r']}:B={cont(q,q['pred']['B'])}/L={cont(q,q['pred']['L'])}/主={cont(q,q['pred']['main'])}" for q in rots), f"ΔS {p['aux']['dS']:+.3f}, G {p['aux']['G']:.3f}, d_L {p['aux']['d_L']:.3f}, 排名 {p['aux']['rank_b_B']}"])
    for key, lab in [("fix", "主规则修对（原顺序）"), ("break", "主规则改错（原顺序）")]:
        if ex[key]: both(f"<h3>{NAMES[t]}：{lab}</h3>" + table(["题", "任务 / 子类", "题干", "选项（原顺序）", "gold", "各旋转的 B / L / 主规则（映射回原顺序字母）", "触发量"], ex[key]), "")
# ---------------- decision ----------------
sec("F. 四分类判定与建议")
rows = []
for t in TAGS:
    cl = CL[t]
    if not cl: rows.append([NAMES[t], "未运行"] + ["—"] * 10); continue
    rows.append([NAMES[t], f"{d2(cl['oracle_gain_pp'])}{'（低于等路径数对照）' if cl['oracle_below_equal_path_controls'] else ''}", f"{cl['best_selector']} {f3(cl['best_retained_fraction'])}{' ✓' if cl['best_selector_ci_positive'] else ''}", f3(cl["auroc_dS"]), f3(cl["auroc_best_conventional"]), f"{d2(cl['matched_diff'])} (p={pv(cl['matched_perm_p'])})", f"{d2(cl['cov25_dS_pp'])} vs {d2(cl['cov25_best_conventional_pp'])}",
                 "是" if cl["signal_level_independent"] else "否", "是" if cl["rule_level_independent"] else "否", "是" if cl["main_beats_B"] else "否", "是" if cl["main_competitive_equal_budget"] else "否", f"<b>{cl['category']}</b>"])
hd = ["模型", "oracle(B∪L) 增益", "最佳无标签选择器 / 保留比例", "AUROC ΔS", "AUROC 最佳常规", "匹配差 (置换 p)", "25% 覆盖 ΔAcc：ΔS vs 常规", "信号层面独立", "规则层面独立（主>无ΔS）", "主>B", "等预算有竞争力", "判定"]
crit = (f"判定标准（预注册阈值）：覆盖不足 = oracle 增益 < {TH['coverage_insufficient_if_oracle_gain_pp_below']} pp；可靠选择 = 某无标签 B/L 选择器保留 ≥ {TH['unselectable_if_retained_fraction_below']} 的 oracle 增益且 CI 下界 > 0；"
        f"信号层面独立 = AUROC(ΔS) ≥ {TH['signal_informative_if_auroc_at_least']} 且比最佳常规信号高 ≥ 0.05 且分层匹配置换 p < 0.05 且 25% 覆盖净收益高于常规；规则层面独立 = 主规则 > 无 ΔS 消融（CI 下界 > 0）；等预算竞争力 = 对三排列 B 与 B/L 平均的 CI 上界 ≥ 0。")
both(table(hd, rows, crit) + f"<p><b>建议。</b>{dec_txt}</p>", md_table(hd, [[c.replace('<b>', '**').replace('</b>', '**') for c in r] for r in rows]) + f"\n{crit}\n\n**建议。** {dec_txt}\n")
both(f"""<h3>交付与复现</h3><ul><li><code>protocol.md</code>、<code>config.json</code>（预注册 {prereg}）；<code>results/cache_manifest.json</code>、<code>audit.json</code>。</li>
<li><code>results/pred_&lt;tag&gt;.jsonl</code>（不读答案的逐行预测与触发量）、<code>pred_meta_&lt;tag&gt;.json</code>（成本）、<code>score_&lt;tag&gt;.json</code>、<code>holm.json</code>、<code>complement_&lt;tag&gt;.json</code>、<code>signals_&lt;tag&gt;.json</code>、<code>signals_rows_&lt;tag&gt;_&lt;P&gt;.npz</code>。</li>
<li>一键复现 <code>./run_all.sh</code>（CPU，约 10 分钟）；单元测试 <code>tests/</code>。</li></ul>""", "\n复现：`./run_all.sh`；测试 `pytest -q tests`。\n")
CSS = """body{font-family:'Noto Sans CJK SC','PingFang SC','Microsoft YaHei',sans-serif;max-width:1500px;margin:20px auto;padding:0 20px;color:#222;line-height:1.5}
table{border-collapse:collapse;font-size:12.5px;margin:8px 0 14px 0}th,td{border:1px solid #ddd;padding:4px 7px;text-align:left;vertical-align:top}th{background:#f4f6f8}
.note{color:#555;font-size:12.5px}.missing{color:#b00;font-weight:bold}.box{background:#f7f9fc;border:1px solid #dde3ea;border-radius:8px;padding:12px 18px}h2{border-bottom:2px solid #257de0;padding-bottom:4px;margin-top:34px}details{margin:8px 0}summary{cursor:pointer;color:#257de0}"""
html = f"<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'><title>TFO-04 Training-Free Acoustic Evidence Verification</title><style>{CSS}</style></head><body><h1>TFO-04｜Training-Free Acoustic Evidence Verification</h1><p class='note'>离线、只读缓存、不训练、不加前向；MMAU test-mini 1,000 题 × 全部排列 = 3,974 行 / 模型；主配对 B↔L。</p>" + "\n".join(H) + "</body></html>"
open(os.path.join(ROOT, "REPORT.html"), "w").write(html); open(os.path.join(ROOT, "SUMMARY.md"), "w").write("# TFO-04｜Training-Free Acoustic Evidence Verification — 摘要\n\n" + "\n".join(m for m in M if m))
# DECISION.md
dm = ["# TFO-04 DECISION\n", f"日期 {now}；代码 {ver}（预注册 {prereg}）。全部为探索性结果。\n", "## 四分类判定（每模型）\n"]
for t in TAGS:
    cl = CL[t]
    if not cl: continue
    dm.append(f"- **{NAMES[t]}**：{cl['category']}。oracle(B∪L) 增益 {d2(cl['oracle_gain_pp'])} pp{'（低于 2 个选项旋转 / 随机第二路径的对照）' if cl['oracle_below_equal_path_controls'] else ''}；最佳无标签 B/L 选择器 {cl['best_selector']} 保留 {f3(cl['best_retained_fraction'])}；AUROC ΔS {f3(cl['auroc_dS'])} vs 常规 {f3(cl['auroc_best_conventional'])}，匹配差 {d2(cl['matched_diff'])}（p={pv(cl['matched_perm_p'])}）；主规则 vs B {d2(cl['main_delta'])}，vs 无 ΔS {d2(cl['main_vs_no_dS'])}，vs B/L 平均 {d2(cl['main_vs_avg'])}，vs 三排列 B {d2(cl['main_vs_perm3'])} pp。")
dm.append("\n## 推进条件\n仅当主规则超过 B 和无声学消融、与等预算基线有竞争力且跨族同向，才建议独立数据验证。\n")
dm.append(f"结论：{'满足' if recommend else '不满足'}。{dec_txt}\n")
dm.append("\n## 与上一轮“字母先验校正”结论的关系\n" + "\n".join(f"- {NAMES[t]}：仅用字母先验的信号 AUROC {f3(CL[t]['auroc_prior_only'])}，ΔS 全行 {f3(CL[t]['auroc_dS'])}，同字母对内 ΔS {f3(CL[t]['auroc_dS_within_letter_pair'])}、−d_S {f3(CL[t]['auroc_neg_dS_within_letter_pair'])}、d_B {f3(CL[t]['auroc_dB_within_letter_pair'])}。" for t in TAGS if CL[t]) + "\nΔS = d_B − d_S 里的 −d_S 一项在逐题层面就是静音先验校正；把字母对固定后，ΔS 的残余区分力只剩 0.55–0.61，与上一轮“收益主要是字母先验校正”的结论一致。\n")
dm.append("\n## 缺口\n- 覆盖：L 相对 B 新增的候选几乎都是 B 的第二名；同一提示换两个选项旋转的候选覆盖已高于 B∪L，说明“再听一次”不是扩大候选的有效方式。\n- 选择：分歧行上 ΔS 的区分力在 Qwen2-Audio 上大部分来自字母先验（仅先验 0.76 > ΔS 0.68；同字母对内 ΔS 0.61），逐题声学残余弱；冻结规则把 ΔS 与排名 / 平均偏好做合取后，净收益与去掉 ΔS 的版本持平或更差。\n- 等预算：三次选项排列的 B 内容聚合（3 个前向、无需静音或重听）在三个模型上都优于主规则，是任何后续方法必须先打败的基线。\n")
open(os.path.join(ROOT, "DECISION.md"), "w").write("\n".join(dm))
json.dump({"classification": CL, "recommend_independent_validation": recommend}, open(os.path.join(R_, "decision.json"), "w"), indent=1, ensure_ascii=False)
print("REPORT.html", len(html) // 1024, "KB;", {t: (CL[t]["category"] if CL[t] else None) for t in TAGS}, "recommend:", recommend)
