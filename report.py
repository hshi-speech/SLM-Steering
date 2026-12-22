"""REPORT.html + SUMMARY.md for TFO-03 from results/*.json and figs/*.png. Every number is read from results; unrun conditions are marked 未运行."""
import json, os, base64, datetime, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo3.common import CFG, ROOT, TAGS, CONDS, code_version
R = os.path.join(ROOT, "results")
NAMES = {"omni3b": "Qwen2.5-Omni-3B", "q2a_instruct": "Qwen2-Audio-7B-Instruct", "voxtral": "Voxtral-Mini-3B"}
SHORT = {"omni3b": "Omni-3B", "q2a_instruct": "Qwen2-Audio", "voxtral": "Voxtral"}
def J(p):
    p = os.path.join(R, p + ".json"); return json.load(open(p)) if os.path.exists(p) else None
def f2(x): return "—" if x is None else f"{x:.2f}"
def f3(x): return "—" if x is None else f"{x:.3f}"
def d2(x): return "—" if x is None else f"{x:+.2f}"
def p1(x): return "—" if x is None else f"{100*x:.1f}"
def ci(c): return "—" if not c else f"[{c[0]:+.2f}, {c[1]:+.2f}]"
def pv(p): return "—" if p is None else (f"{p:.4f}" if p >= 1e-4 else f"{p:.1e}")
def seg(c): return " ".join(CFG["conditions"][c]["segments"])
def table(head, rows, note=None):
    h = "<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr></thead><tbody>"
    for r in rows: h += "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    h += "</tbody></table>"
    return h + (f"<p class='note'>{note}</p>" if note else "")
def md_table(head, rows):
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    for r in rows: s += "| " + " | ".join(str(c) for c in r) + " |\n"
    return s
def img(p):
    p = os.path.join(ROOT, "figs", p)
    if not os.path.exists(p): return f"<p class='missing'>图缺失：{os.path.basename(p)}（未生成）</p>"
    return f"<img src='data:image/png;base64,{base64.b64encode(open(p,'rb').read()).decode()}' style='max-width:100%'>"
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M"); ver = code_version()
prereg = open(os.path.join(R, "CODE_VERSION_PREREG.txt")).read().strip() if os.path.exists(os.path.join(R, "CODE_VERSION_PREREG.txt")) else "—"
AUD = J("audit"); P0 = {t: J(f"p0_{t}") for t in TAGS}; SC = {t: J(f"score_{t}") for t in TAGS}; SM = {t: J(f"smoke_{t}") for t in TAGS}; ME = {t: J(f"mech_{t}") for t in TAGS}
MAN = J("manifest") or {}
unrun = {t: [c for c in CONDS if not SC[t] or c not in SC[t]["conditions"]] for t in TAGS}
H = []; M = []
def both(html, md=None):
    H.append(html); M.append(md if md is not None else "")
def sec(title, level=2):
    both(f"<h{level}>{title}</h{level}>", f"\n{'#' * level} {title}\n")
# ============ headline ============
def comp(t, name):
    s = SC[t]; return s["comparisons"].get(name) if s else None
def acc(t, c):
    s = SC[t]; return s["conditions"][c]["acc_item"] if s and c in s["conditions"] else None
head_lines = []
for t in TAGS:
    p0 = P0[t]; s = SC[t]
    if not p0: continue
    sw = p0["same_wrong_all"]; g = sw["groups"][str(CFG["p0"]["threshold_main"])]
    line = (f"<b>{NAMES[t]}</b>：P0 同错组 {sw['rows']} 行 / {sw['items']} 题，ΔS&gt;0.10 的占 {100*g['support_up']:.1f}%，ΔS、ΔM 同为正 {100*sw['frac_both_pos']:.1f}%，中位 ΔS {sw['dS_median']:+.3f}，翻转还差中位 {sw['gap_to_flip_median']:.2f} logit。")
    if s:
        c = {n: comp(t, n) for n in ["FQ-B", "FQ-RQ", "L-FQ", "L-RR", "L-B", "L-LS"]}
        line += (f" B {f2(acc(t,'B'))} → FQ {f2(acc(t,'FQ'))}（FQ−B {d2(c['FQ-B']['delta_pp']) if c['FQ-B'] else '未运行'} {ci(c['FQ-B']['ci95']) if c['FQ-B'] else ''}；FQ−RQ {d2(c['FQ-RQ']['delta_pp']) if c['FQ-RQ'] else '未运行'}）"
                 f" → L {f2(acc(t,'L'))}（L−B {d2(c['L-B']['delta_pp']) if c['L-B'] else '未运行'} {ci(c['L-B']['ci95']) if c['L-B'] else ''}；L−FQ {d2(c['L-FQ']['delta_pp']) if c['L-FQ'] else '未运行'}；L−RR {d2(c['L-RR']['delta_pp']) if c['L-RR'] else '未运行'}；L−LS {d2(c['L-LS']['delta_pp']) if c['L-LS'] else '未运行'}）。")
        dec = s["decision"]
        if dec["advance_relisten"]: line += " 判定：<b>重听可推进</b>。"
        elif dec["keep_question_first"]: line += " 判定：<b>保留单音频问题前置，重听不推进</b>。"
        else: line += " 判定：<b>两者均无净收益</b>。"
    else: line += " P1/P2 未运行。"
    head_lines.append(line)
def failing_links(t):
    s = SC[t]
    if not s: return "未运行"
    d = s["decision"]; out = []
    if not d["FQ_beats_B"]: out.append("FQ 不优于 B")
    elif not d["FQ_beats_RQ"]: out.append("FQ 优于 B 但不优于同文字量的 RQ（增益来自问题重复/文字量，而非问题前置）")
    if d["FQ_beats_B"] and d["FQ_beats_RQ"] and d["FQ_real_gain_exceeds_B_real_gain"] is False: out.append("FQ 的增益在静音条件同样出现（不是声学证据）")
    if not d["L_beats_B"]: out.append("L 不优于 B")
    else:
        if not d["L_beats_FQ"]: out.append("L 优于 B 但不优于 FQ（第二次听没有额外价值）")
        if not d["L_beats_RR"]:
            ln = s["comparisons"].get("L-LN"); ln_txt = f"，且与 LN 持平（L−LN {d2(ln['delta_pp'])} {ci(ln['ci95'])}，中间文字是否为问题无关）" if ln and ln["ci95"][0] <= 0 <= ln["ci95"][1] else ""
            out.append("L 优于 B 但不优于 RR（增益来自重复音频/预算，而非问题时机）" + ln_txt)
        if not d["L_beats_LS"]: out.append("L 不优于 LS（第二段真实音频无价值）")
    return "；".join(out) if out else "各环节均通过"
decision_lines = [f"<b>{SHORT[t]}</b>：{failing_links(t)}" for t in TAGS]
overall = []
anyL = any(SC[t] and SC[t]["decision"]["advance_relisten"] for t in TAGS); anyFQ = any(SC[t] and SC[t]["decision"]["keep_question_first"] for t in TAGS)
if anyL: overall.append("至少一个模型满足重听推进条件（L 同时优于 B、FQ、RR 且第二段真实音频优于静音）。")
elif anyFQ: overall.append("只有问题前置（FQ）在部分模型上有净收益；按预注册规则优先保留单音频方案，不推进重听。")
else: overall.append("没有模型满足问题前置或重听的推进条件：停止模板搜索。")
obs = []
for t in TAGS:
    s_ = SC[t]
    if not s_: continue
    c = s_["comparisons"]; cq = s_["count_questions"]
    if "RR-B" in c and c["RR-B"]["ci95"][0] > 0: obs.append(f"{SHORT[t]}：重复音频本身有效，RR−B {d2(c['RR-B']['delta_pp'])} {ci(c['RR-B']['ci95'])}，LN−B {d2(c['LN-B']['delta_pp']) if 'LN-B' in c else '—'}，与问题位置无关")
    if "L" in cq["delta_vs_B"] and cq["delta_vs_B"]["L"]["ci95"][1] < 0: obs.append(f"{SHORT[t]}：计数类题（{cq['n_items']} 题）在 L 下 {d2(cq['delta_vs_B']['L']['delta_pp'])} {ci(cq['delta_vs_B']['L']['ci95'])}，RR {d2(cq['delta_vs_B']['RR']['delta_pp'])}，重复播放让它多数")
    if "LS-B" in c and c["LS-B"]["ci95"][1] < -2: obs.append(f"{SHORT[t]}：第二段换静音 LS−B {d2(c['LS-B']['delta_pp'])}、换错配 LM−B {d2(c['LM-B']['delta_pp']) if 'LM-B' in c else '—'}，模型把最后一段音频当主证据")
    if "B_dup-B" in c: obs.append(f"{SHORT[t]}：双段批次编码的数值差异本身 B_dup−B {d2(c['B_dup-B']['delta_pp'])} {ci(c['B_dup-B']['ci95'])}；扣除后 L−B_dup {d2(c['L-B_dup']['delta_pp']) if 'L-B_dup' in c else '—'}，RR−B_dup {d2(c['RR-B_dup']['delta_pp']) if 'RR-B_dup' in c else '—'}")
    if "F-B" in c and c["F-B"]["ci95"][1] < 0: obs.append(f"{SHORT[t]}：问题只放在音频前（F）{d2(c['F-B']['delta_pp'])} {ci(c['F-B']['ci95'])}，音频后必须有问题")
overall.append("所有结果均为探索性，未在独立数据上验证。")
both(f"""<div class='box'><h2 style='margin-top:0'>开头说明</h2>
<p><b>上一轮问题。</b>TFO-01 用中间层字母排名纠错，三个模型分别下降 1.04 / 2.06 / 5.68 pp；TFO-02 发现真实音频与静音选中同一错误答案时，换音频引起的答案位置表示变化只有音频修正组的一半。相同的 top-1 仍可能掩盖正确候选获得的支持；三个模型的原模板都把音频放在问题前，因果 decoder 处理音频位置时还看不到问题。</p>
<p><b>本轮尝试。</b>P0：离线复用 TFO-01 的真实 / 静音 / 错配 logits，在"同错组"里看正确候选的相对得分是否被真实音频抬高。P1：问题前置（F、FQ、RQ、FN 及 B/FQ/RQ 的静音版）。P2：看过问题后在同一上下文里再接收一次原音频（L）及 RR / LN / LS / LM / X N S Q O 对照。14 个条件 + 1 个数值对照（B_dup）× 3,974 行 × 3 个模型，全部冻结、无标签、单次前向，预测先落盘再评分。</p>
<p><b>关键数字。</b></p><ul>{''.join(f'<li>{l}</li>' for l in head_lines)}</ul>
<p><b>失败集中在哪一环。</b></p><ul>{''.join(f'<li>{l}</li>' for l in decision_lines)}</ul>
<p><b>补充观察。</b></p><ul>{''.join(f'<li>{l}</li>' for l in obs) or '<li>无</li>'}</ul>
<p><b>下一步决定。</b>{' '.join(overall)}</p>
<p class='note'>代码版本 {ver}（预注册提交 {prereg}）；生成时间 {now}；未运行条件：{'; '.join(f'{SHORT[t]}: ' + (', '.join(unrun[t]) if unrun[t] else '无') for t in TAGS)}。</p></div>""",
     "## 开头说明\n\n**上一轮问题。** TFO-01 中间层纠错三模型分别 −1.04 / −2.06 / −5.68 pp；TFO-02 同错组的答案位置表示变化只有音频修正组的一半。\n\n**本轮尝试。** P0 离线支持度分析；P1 问题前置（B/F/FQ/RQ/FN + 静音版）；P2 带问题重听（L/RR/LN/LS/LM/XNSQO）。14 条件 + B_dup 数值对照 × 3,974 行 × 3 模型，冻结、无标签、单次前向。\n\n**关键数字。**\n" + "\n".join("- " + l.replace("<b>", "**").replace("</b>", "**").replace("&gt;", ">") for l in head_lines) + "\n\n**失败集中在哪一环。**\n" + "\n".join("- " + l.replace("<b>", "**").replace("</b>", "**") for l in decision_lines) + "\n\n**补充观察。**\n" + "\n".join("- " + l for l in obs) + f"\n\n**下一步决定。** {' '.join(overall)}\n\n代码版本 {ver}（预注册 {prereg}）；未运行：" + "; ".join(f"{SHORT[t]}: " + (", ".join(unrun[t]) if unrun[t] else "无") for t in TAGS) + "\n")
# ============ 1 protocol / audit ============
sec("1. 协议与缓存审计")
if AUD:
    rows = []
    for t in TAGS:
        a = AUD["models"][t]
        rows.append([NAMES[t], "是" if a["rows_aligned_with_TFO01_cache"] else "否", a["rows"], str(a["K_hist_rows"]), f2(a["acc"]["audio"]["per_item_mean"]), f2(a["acc"]["audio"]["original_order_r0"]), f2(a["acc"]["audio"]["content_soft_K_forwards"]),
                     f2(a["expected_native_item_acc"]), "是" if a["native_matches_expected_2dp"] else "否", f2(a["acc"]["silence"]["per_item_mean"]), f2(a["acc"]["mismatch"]["per_item_mean"]), p1(a["first_token_letter_rate"]["audio"]), f"{a['tokens']['audio']['mean_total']:.0f} / {a['tokens']['audio']['mean_audio']:.0f}"])
    hd = ["模型", "行对齐 TFO-01", "行数", "每行候选数直方图", "原生逐题均值", "原顺序 r=0", "跨排列内容聚合 (K 次前向)", "预期", "一致", "静音逐题", "错配逐题", "原生首 token 字母率 %", "平均 token / 音频 token"]
    both(table(hd, rows, f"题目表：{AUD['items']['n']} 题，K 直方图 {AUD['items']['K_hist']}，{AUD['items']['rows']} 行，{AUD['items']['unique_clips']} 个不同音频；parquet md5 {AUD['parquet_md5']}（预期 {AUD['parquet_md5_expected']}）。三种口径分开报告：逐题均值（主）、原顺序、跨排列按内容聚合。"), md_table(hd, rows))
    rows = []
    for t in TAGS:
        d = AUD["models"][t]["debias_check"]; r2 = d.get("TFO02_reported", {})
        rows.append([NAMES[t], d2(d["silence_prior_all_rows"]["delta_pp"]), ci(d["silence_prior_all_rows"]["ci95"]), d2(d["audio_prior_all_rows"]["delta_pp"]), ci(d["audio_prior_all_rows"]["ci95"]), d2(d["silence_prior_K4_rows_only"]["delta_pp"]), d2(d["audio_prior_K4_rows_only"]["delta_pp"]),
                     d2(r2.get("full_silenceprior_delta_pp")), d2(r2.get("full_audioprior_delta_pp")), d2(r2.get("n20_silenceprior_delta_pp")), d2(r2.get("n20_audioprior_delta_pp"))])
    hd = ["模型", "静音先验（全行）Δpp", "CI", "音频先验（全行）Δpp", "CI", "静音先验（仅 K=4 行估计）", "音频先验（仅 K=4 行估计）", "TFO-02 报告 静音全集", "TFO-02 报告 音频全集", "TFO-02 20 题静音", "TFO-02 20 题音频"]
    both(f"<h3>去偏数字来源核对（+2.18 与 +1.20）</h3>" + table(hd, rows, AUD["debias_resolution"]), "\n**去偏来源核对。** " + AUD["debias_resolution"] + "\n\n" + md_table(hd, rows))
else: both("<p class='missing'>审计未运行</p>", "审计未运行")
# smoke
rows = []; ex_rows = []
for t in TAGS:
    s = SM[t]
    if not s: rows.append([NAMES[t], "未运行"] + ["—"] * 8); continue
    cc = s["cache_check"]; ex = s["examples"][0]
    rows.append([NAMES[t], f"{max(cc['B_vs_TFO01_audio_max_abs_logit_diff']):.3f}", "是" if all(cc["B_argmax_agree"]) else "否", f"{max(cc['B_S_vs_TFO01_silence_max_abs_logit_diff']):.3f}", f"{s['peak_mem_GB']:.1f}",
                 f"{s['question_token_length']['p50']:.0f} / {s['question_token_length']['max']}", f"{s['neutral_pick_abs_diff_mean']:.2f}", "是" if all(v["position_ids"] != "NOT sequential" for v in ex["conds"].values()) else "否",
                 "是" if all(v["attention_mask_all_ones"] and not v["truncated"] for v in ex["conds"].values()) else "否", f"{s['model_max_length']}"])
    for c, v in ex["conds"].items():
        ex_rows.append([SHORT[t], c, seg(c), v["n_tokens"], v["n_audio_tokens"], v["n_audio_segments"], " ".join(f"{r[0]}×{r[1]}" for r in v["runs"]), v["position_ids"], v["top1_token"], f"{v['seconds']:.3f}"])
hd = ["模型", "B vs TFO-01 真实 max|Δlogit|", "argmax 一致", "B_S vs TFO-01 静音 max|Δ|", "峰值显存 GB", "题干 token 中位 / 最大", "N 与 Q 的 token 差均值", "位置编码顺序", "mask 全 1 且无截断", "tokenizer 上限"]
both("<h3>无标签小批次检查（3 题 × 14 条件）</h3>" + table(hd, rows, "注意力实现 sdpa（TFO-01 为 eager），差异为 bf16 噪声。") +
     "<details><summary>每个条件的实际 decoder token 结构（第 0 题）</summary>" + table(["模型", "条件", "顺序", "token 数", "音频 token", "音频段数", "run 结构", "位置编码", "原生首 token", "前向秒"], ex_rows) + "</details>", md_table(hd, rows))
# encoder numeric difference between one- and two-segment inputs, and the B_dup control
rows = []
for t in TAGS:
    for attn in ["sdpa", "eager"]:
        dg = J(f"diag_encoder_{t}_{attn}")
        if not dg: continue
        v = list(dg["items"].values())
        rows.append([NAMES[t], attn, len(v), f"{min(x['L_seg1_vs_B']['rel_fro'] for x in v):.3f}–{max(x['L_seg1_vs_B']['rel_fro'] for x in v):.3f}", f"{min(x['L_seg2_vs_L_seg1']['rel_fro'] for x in v):.3f}–{max(x['L_seg2_vs_L_seg1']['rel_fro'] for x in v):.3f}",
                     f"{min(x['L_seg1_vs_B']['cos_min'] for x in v):.2f}", f"{np.mean([x['L_seg1_vs_B']['n_tok_cos_below_0.99'] for x in v]):.1f} / {v[0]['n_tok'][0]}", f"{max(x['B_repeat_vs_B']['rel_fro'] for x in v):.0e}" if "B_repeat_vs_B" in v[0] else "—"])
hd = ["模型", "attention", "题数", "L 第一段 vs B（相对 F 范数差）", "L 第二段 vs 第一段", "逐 token 最小余弦", "余弦<0.99 的 token 数 / 段长", "B 重复运行 vs B"]
rows2 = []
for t in TAGS:
    ec = J(f"embed_check_{t}"); sc = SC[t]; cm = sc["comparisons"].get("B_dup-B") if sc else None
    if not ec: rows2.append([NAMES[t], "未运行"] + ["—"] * 7); continue
    rows2.append([NAMES[t], f"{ec['path_reproduces_native_B']['max_abs_logit_diff']:.3f} / {100*ec['path_reproduces_native_B']['argmax_agree_rate']:.0f}%", f"{ec['dup_vs_single_embeddings']['rel_fro_mean']:.3f}（最大 {ec['dup_vs_single_embeddings']['rel_fro_max']:.3f}）", f"{ec['dup_vs_single_embeddings']['min_cos']:.2f}",
                  p1(ec.get("B_dup_argmax_agree_with_B_all_rows")), f2(acc(t, "B_dup")), (f"{d2(cm['delta_pp'])} {ci(cm['ci95'])}" if cm else "—"), (f"{cm['wrong_to_right']} / {cm['right_to_wrong']}" if cm else "—"),
                  " ; ".join(f"{n} {d2(sc['comparisons'][n]['delta_pp'])} {ci(sc['comparisons'][n]['ci95'])}" for n in ["L-B_dup", "RR-B_dup", "LN-B_dup", "LS-B_dup"] if sc and n in sc["comparisons"])])
hd2 = ["模型", "嵌入插入路径复现原生 B：max|Δlogit| / argmax 一致（前 40 行）", "双段批次嵌入 vs 单段嵌入（相对 F 范数差，前 40 行）", "最小 token 余弦", "B_dup 与 B 预测一致率（全部行）", "B_dup 逐题准确率", "B_dup − B (pp) [CI]", "修对 / 改错", "双段条件相对 B_dup"]
both("<h3>双段音频输入的编码数值差异与 B_dup 对照（独立标记：嵌入插入，非原生提示）</h3>" + table(hd, rows, "三个编码器都是确定性的（B 重复 = 0），但同一音频在“一段”与“两段”输入下得到的 decoder 音频嵌入相差百分之几（bf16；eager 与 sdpa 都有；Omni 把多段打包成一个序列，故第二段与第一段也略有差异）。所有单段条件共享 B 的嵌入；所有双段条件（L/RR/LN/LS/LM/XNSQO）共享双段嵌入。")
     + table(hd2, rows2, "B_dup = B 的提示 + 双段批次中第一段的嵌入，由 pre-hook 截取后拼入 B 的 inputs_embeds，再跑语言模型；用 B 自己的嵌入走同一路径必须复现 B 的 logits（第二列）。B_dup − B 就是数值差异本身对准确率的影响；双段条件相对 B_dup 的差值是扣除该影响后的效应。预注册的主比较仍以 B 为基线。"),
     "\n**双段批次编码数值差异 / B_dup 对照**\n\n" + md_table(hd, rows) + "\n" + md_table(hd2, rows2))
# ============ 2 P0 ============
sec("2. P0｜答案没变，正确候选有没有获得支持？")
both(img("f1_p0.png"), "![P0](figs/f1_p0.png)")
rows = []; tau = str(CFG["p0"]["threshold_main"])
for t in TAGS:
    p = P0[t]
    if not p: rows.append([NAMES[t], "未运行"] + ["—"] * 12); continue
    for key, lab in [("same_wrong_all", "单排列同错（全部）"), ("same_wrong_stable", "全部排列始终选同一错误内容"), ("same_wrong_unstable", "其余同错行")]:
        sw = p[key]; g = sw["groups"][tau]; g0 = sw["groups"]["0.0"]; g25 = sw["groups"]["0.25"]
        rows.append([NAMES[t], lab, f"{sw['rows']} / {sw['items']}", f"{100*g['support_up']:.1f} [{100*sw['frac_up_ci95'][0]:.1f}, {100*sw['frac_up_ci95'][1]:.1f}]", f"{100*g['support_flat']:.1f}", f"{100*g['support_down']:.1f}",
                     f"{100*g25['support_up']:.1f} / {100*g25['support_flat']:.1f} / {100*g25['support_down']:.1f}", f"{100*sw['frac_dS_pos']:.1f}", f"{100*sw['frac_both_pos']:.1f} [{100*sw['frac_both_pos_ci95'][0]:.1f}, {100*sw['frac_both_pos_ci95'][1]:.1f}]",
                     f"{sw['dS_mean_item_weighted']:+.3f} / {sw['dS_median']:+.3f}", f"{sw['dM_mean_item_weighted']:+.3f} / {sw['dM_median']:+.3f}", f"{sw['gap_to_flip_median']:.2f}", f"{100*sw['gold_rank_improved']:.1f} / {100*sw['gold_rank_worsened']:.1f}", f"{100*sw['frac_gap_below_dS_up']:.1f}"])
hd = ["模型", "集合", "行 / 题", "支持增强 % (ΔS>0.10) [CI]", "近似不变 %", "支持减弱 %", "τ=0.25：增强/不变/减弱", "ΔS>0 %", "ΔS、ΔM 同为正 % [CI]", "ΔS 均值(题等权) / 中位", "ΔM 均值 / 中位", "翻转还差中位 logit", "gold 排名上升 / 下降 %", "ΔS>0.10 且 ΔS 已超过翻转所需 %"]
both(table(hd, rows, "字母 logits 来自 bf16 输出，分辨率 0.125，故 τ=0 与 τ=0.10 的分组相同（近似不变 = 差为 0）；τ=0.25 作敏感性。题等权：每题的同错行合计权重 1。CI 为音频簇 10,000 次 bootstrap。"), md_table(hd, rows))
rows = []
for t in TAGS:
    p = P0[t]
    if not p: continue
    for grp, lab in [("by_task", "任务域"), ("by_letter_a", "所选错误字母"), ("by_gold_letter", "gold 字母"), ("by_rotation_consistency", "旋转一致性"), ("by_rotation", "旋转 r")]:
        for k, sw in p[grp].items():
            if sw.get("rows", 0) == 0: continue
            g = sw["groups"][tau]
            rows.append([SHORT[t], lab, k, f"{sw['rows']} / {sw['items']}", f"{100*g['support_up']:.1f}", f"{100*g['support_flat']:.1f}", f"{100*g['support_down']:.1f}", f"{100*sw['frac_both_pos']:.1f}", f"{sw['dS_median']:+.3f}", f"{sw['gap_to_flip_median']:.2f}"])
hd = ["模型", "分层", "取值", "行 / 题", "增强 %", "不变 %", "减弱 %", "同为正 %", "ΔS 中位", "翻转还差中位"]
both("<details><summary>分层：任务域 / 原始字母 / gold 字母 / 旋转一致性 / 旋转</summary>" + table(hd, rows) + "</details>", "")
rows = []
for t in TAGS:
    p = P0[t]
    if not p: continue
    for k, v in p["control_silence_reference"].items():
        rows.append([SHORT[t], k, f"{v['rows']} / {v['items']}", f"{v['dS_ref_silence_mean']:+.3f}", f"{v['median']:+.3f}", f"{100*v['frac_pos']:.1f}"])
hd = ["模型", "静音答错行按真实音频结果分", "行 / 题", "ΔS′ 均值（参照 = 静音预测）", "中位", "ΔS′>0 %"]
rows2 = []
for t in TAGS:
    p = P0[t]
    if not p: continue
    for c, v in p["gold_logodds_delta_by_cell"].items():
        rows2.append([SHORT[t], c, v["rows"], f"{v['mean_item']:+.3f}", f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]", f"{100*v['frac_pos']:.1f}"])
hd2 = ["模型", "分组（TFO-02 五格）", "行", "gold 对其余候选 log-odds 的变化（真实 − 静音），题均", "CI", ">0 %"]
rows3 = []
for t in TAGS:
    p = P0[t]
    if not p: continue
    d = p["debiased_same_wrong"]; a = p["content_aggregated_same_wrong"]
    rows3.append([SHORT[t], "固定静音先验去偏后重新定义同错组", f"{d['rows']} / {d['items']}", f"{100*d['groups']['support_up']:.1f} / {100*d['groups']['support_flat']:.1f} / {100*d['groups']['support_down']:.1f}", f"{100*d['frac_both_pos']:.1f}", f"{d['dS_mean_item_weighted']:+.3f}"])
    rows3.append([SHORT[t], "跨排列按内容聚合（K 次前向）后的同错题", f"— / {a['items']}", f"{100*a['groups']['support_up']:.1f} / {100*a['groups']['support_flat']:.1f} / {100*a['groups']['support_down']:.1f}", f"{100*a['frac_both_pos']:.1f}", f"{a['dS_mean']:+.3f}（每旋转均值尺度）"])
hd3 = ["模型", "变体", "行 / 题", "增强 / 不变 / 减弱 %", "同为正 %", "ΔS 均值"]
both("<h3>全题对照、log-odds、去偏与跨排列</h3>" + table(hd, rows, "参照固定为静音预测 s：ΔS′ = [z_X(g) − z_X(s)] − [z_S(g) − z_S(s)]；按真实音频的结果事后分组，仅作解释。") + table(hd2, rows2) + table(hd3, rows3),
     "\n**全题对照（参照 = 静音预测）**\n\n" + md_table(hd, rows) + "\n" + md_table(hd3, rows3))
# ============ 3 P1 ============
sec("3. P1｜问题前置")
def cond_table(stage):
    rows = []
    for t in TAGS:
        s = SC[t]
        for c in [c for c in CONDS if CFG["conditions"][c]["stage"] == stage]:
            if not s or c not in s["conditions"]: rows.append([SHORT[t], c, seg(c), "未运行"] + ["—"] * 11); continue
            v = s["conditions"][c]; cm = s["comparisons"].get(f"{c}-B")
            rows.append([SHORT[t], c, seg(c), f2(v["acc_item"]), f2(v["acc_r0"]), f2(v["acc_content_soft_K"]), (f"{d2(cm['delta_pp'])} {ci(cm['ci95'])}" if cm else "基线"), (f"{cm['wrong_to_right']} / {cm['right_to_wrong']} / {cm['wrong_to_wrong']} / 净 {cm['net']:+d}" if cm else "—"),
                         f"{v['rotation_content_consistency']:.1f}", f"{v['first_token_letter_rate']:.1f}", v["audio_encodes_per_item"], f"{v['mean_tokens']:.0f}", f"{1000*v['mean_forward_sec']:.0f}", f2(v["peak_mem_GB"]), " / ".join(f"{v['by_task'][k]:.1f}" for k in ["sound", "music", "speech"])])
    return rows
hd = ["模型", "条件", "顺序", "逐题准确率 %", "原顺序 r=0", "跨排列内容聚合", "Δ vs B (pp) [95% CI]", "修对 / 改错 / 错换错 / 净", "旋转内容一致率 %", "首 token 字母率 %", "音频编码次数", "decoder token 均值", "前向 ms", "峰值显存 GB", "sound / music / speech"]
both(table(hd, cond_table("P1")), md_table(hd, cond_table("P1")))
def comp_table(names):
    rows = []
    for t in TAGS:
        s = SC[t]
        for n in names:
            cm = s["comparisons"].get(n) if s else None
            if not cm: rows.append([SHORT[t], n, "未运行"] + ["—"] * 8); continue
            rows.append([SHORT[t], n, d2(cm["delta_pp"]), ci(cm["ci95"]), pv(cm["p_signflip"]), pv(cm.get("p_holm")) if "p_holm" in cm else "（非主比较）", f"{cm['wrong_to_right']} / {cm['right_to_wrong']} / {cm['wrong_to_wrong']}", d2(cm["delta_r0_pp"]), pv(cm["mcnemar_r0_p"]), d2(cm["delta_soft_pp"]), " / ".join(f"{cm['by_task_delta_pp'][k]:+.1f}" for k in ["sound", "music", "speech"])])
    return rows
hdc = ["模型", "比较", "Δpp（逐题）", "95% CI（音频簇 bootstrap）", "簇符号翻转 p", "Holm p（4 个主比较）", "修对 / 改错 / 错换错", "Δ 原顺序", "McNemar p (r=0)", "Δ 跨排列聚合", "sound / music / speech Δ"]
both("<h3>主比较 FQ−B、FQ−RQ；辅看 FQ−FN、F−B</h3>" + table(hdc, comp_table(["FQ-B", "FQ-RQ", "FQ-FN", "F-B", "RQ-B", "FN-B"])), "\n**P1 比较**\n\n" + md_table(hdc, comp_table(["FQ-B", "FQ-RQ", "FQ-FN", "F-B"])))
rows = []
for t in TAGS:
    s = SC[t]
    if not s: continue
    for k, v in s["real_vs_silence"].items(): rows.append([SHORT[t], k, d2(v["delta_pp"]), ci(v["ci95"]), {"value of the second real segment with vs without the question before it": "第二段真实音频的价值：前面有问题（L−LS）vs 前面是中性文字（LN−XNSQO）"}.get(v.get("note", ""), v.get("note", ""))])
hd = ["模型", "量", "Δpp", "95% CI", "说明"]
both("<h3>真实 vs 静音：问题前置的增益是否也出现在无声条件？</h3>" + table(hd, rows, "DiD = (FQ − FQ_S) − (B − B_S)：问题前置带来的“真实音频收益”相对基线的变化；为正表示前置让模型从真实音频中多拿到了东西，而不是文字本身更好答。") + table(hdc, comp_table(["B_S-B", "FQ_S-FQ", "RQ_S-RQ", "FQ_S-B_S", "RQ_S-B_S", "FQ_S-RQ_S"])), "\n**真实 vs 静音**\n\n" + md_table(hd, rows))
# mechanism
rows = []
for t in TAGS:
    m = ME[t]
    if not m: rows.append([NAMES[t], "未运行"] + ["—"] * 8); continue
    w = m["window_mean"]; di = m.get("decoder_input_at_first_audio_span_vs_B", {}); d2_ = m.get("decoder_input_second_span_vs_first_span_L", {})
    def rel(d): return "—" if not d or d.get("rel_fro") is None else f"{d['rel_fro']:.1e} (cos≥{d['min_cos']:.4f})"
    rows.append([NAMES[t], len(m["sample_items"]), f"{m['window_1idx'][0]}–{m['window_1idx'][1]}", f3(w["AUD1_F_vs_B"]), f3(w["AUD1_FN_vs_B"]), f3(w["AUD1_FQ_vs_B"]), f3(w["L_AUD2_vs_L_AUD1"]), f3(w["L_AUD2_vs_FQ_AUD1"]), f3(w["B_AUD1_item_vs_other_item"]), f3(w["LAST_F_vs_B"]), f3(w["LAST_FQ_vs_B"]), f3(w["LAST_L_vs_B"]), f3(w["B_LAST_item_vs_other_item"]),
                 " / ".join(f"{k}:{rel(v)}" for k, v in di.items()), rel(d2_)])
hd = ["模型", "题数", "窗口层", "音频段 F vs B", "音频段 FN vs B", "音频段 FQ vs B", "L 第二段 vs 第一段", "L 第二段 vs FQ 段", "参考：不同题音频段", "末位 F vs B", "末位 FQ vs B", "末位 L vs B", "参考：不同题末位", "decoder 收到的音频嵌入 vs B（相对 F 范数差）", "L 第二段嵌入 vs 第一段"]
both("<h3>机制线索：相同音频在不同前缀下的 decoder 表示（固定抽样）</h3>" + img("f5_mech.png") + table(hd, rows, "“decoder 收到的音频嵌入”= 冻结音频塔 + 投影后、散布到音频占位位置的 inputs_embeds，不含任何文本信息，各前缀下应相同（差异只能来自批内 bf16 数值噪声）；decoder 各层音频段状态的差异全部来自前缀。中心化余弦距离，减去 B 条件的逐层均值。"), md_table(hd, rows))
# ============ 4 P2 ============
sec("4. P2｜看过问题后重听")
both(table(hd := ["模型", "条件", "顺序", "逐题准确率 %", "原顺序 r=0", "跨排列内容聚合", "Δ vs B (pp) [95% CI]", "修对 / 改错 / 错换错 / 净", "旋转内容一致率 %", "首 token 字母率 %", "音频编码次数", "decoder token 均值", "前向 ms", "峰值显存 GB", "sound / music / speech"], cond_table("P2")), md_table(hd, cond_table("P2")))
both("<h3>首要比较 L−FQ、L−RR；同时报告 L−B、L−RQ、L−LN、L−LS、L−LM</h3>" + table(hdc, comp_table(["L-FQ", "L-RR", "L-B", "L-RQ", "L-LN", "L-LS", "L-LM", "XNSQO-B", "L-XNSQO", "LS-XNSQO", "B_dup-B", "L-B_dup", "RR-B_dup", "LN-B_dup", "LS-B_dup"])), "\n**P2 比较**\n\n" + md_table(hdc, comp_table(["L-FQ", "L-RR", "L-B", "L-RQ", "L-LN", "L-LS", "L-LM"])))
both(img("f2_gain.png") + img("f3_fixbreak.png"), "![gain](figs/f2_gain.png)\n\n![fixbreak](figs/f3_fixbreak.png)")
rows = []
for t in TAGS:
    s = SC[t]
    if not s: continue
    cq = s["count_questions"]
    rows.append([SHORT[t], cq["n_items"], " / ".join(f"{c} {cq['acc'][c]:.1f}" for c in ["B", "FQ", "RQ", "L", "RR", "LN"] if c in cq["acc"]), " / ".join(f"{c} {d2(v['delta_pp'])} {ci(v['ci95'])}" for c, v in cq["delta_vs_B"].items()), (f"{d2(cq['L_minus_B_non_count']['delta_pp'])} {ci(cq['L_minus_B_non_count']['ci95'])}" if "L_minus_B_non_count" in cq else "—")])
hd = ["模型", "计数类题数", "各条件准确率 %", "Δ vs B", "L−B（非计数题）"]
both("<h3>计数类题是否因重复播放出现系统性错误</h3>" + table(hd, rows, "计数类 = 子类 Counting 或题干含 how many / number of / count / how often。"), "\n**计数类题**\n\n" + md_table(hd, rows))
# ============ 5 tracking ============
sec("5. P0 固定分组在 P1/P2 下的修复与损伤")
both(img("f4_tracking.png"), "![tracking](figs/f4_tracking.png)")
rows = []
for t in TAGS:
    s = SC[t]
    if not s or not s.get("p0_tracking"): continue
    tr = s["p0_tracking"]
    for gname, v in tr.items():
        if not isinstance(v, dict): continue
        rows.append([SHORT[t], gname, f"{v['rows']} / {v['items']}"] + [f"{v['acc'][c]:.1f}" if c in v["acc"] else "未运行" for c in ["B", "F", "FQ", "RQ", "FN", "L", "RR", "LN", "LS", "LM"]])
hd = ["模型", "P0 分组", "行 / 题", "B", "F", "FQ", "RQ", "FN", "L", "RR", "LN", "LS", "LM"]
notes = "; ".join(f"{SHORT[t]} 新跑 B 与 TFO-01 真实预测一致率 {SC[t]['p0_tracking'].get('B_agrees_with_TFO01_audio_pred', float('nan')):.1f}%" for t in TAGS if SC[t] and SC[t].get("p0_tracking"))
both(table(hd, rows, "组内准确率（题等权，%）。同错三组在 B 下按定义全错，数值即修复率；文本可解 / 音频修正组在 B 下全对，100 − 数值即损伤率。分组来自 TFO-01 缓存，仅用于事后解释。" + notes), md_table(hd, rows))
# ============ 6 debias ============
sec("6. 敏感性：固定无标签静音先验去偏后")
rows = []
for t in TAGS:
    s = SC[t]
    if not s: continue
    d = s["debias_sensitivity"]
    rows.append([SHORT[t], str(d["prior"]), " / ".join(f"{c} {d['acc_item'][c]:.2f} ({d['delta_vs_native_same_cond'][c]:+.2f})" for c in ["B", "FQ", "RQ", "L", "RR"] if c in d["acc_item"]), " / ".join(f"{n} {d2(v['delta_pp'])} {ci(v['ci95'])}" for n, v in d["comparisons"].items())])
hd = ["模型", "先验（A–D）", "去偏后准确率（括号内 = 相对同条件原生）", "去偏后的主比较"]
both(table(hd, rows, "先验 = TFO-01 静音运行的字母 softmax 均值（全部行，按每行 K 个有效字母重新归一），与 TFO-02 相同；不用标签。"), md_table(hd, rows))
# ============ 7 cases ============
sec("7. 案例（原顺序）")
for t in TAGS:
    s = SC[t]
    if not s or not s.get("cases"): continue
    for key, lab in [("L_fixes_B", "L 修对 / B 错"), ("L_breaks_B", "L 改错 / B 对"), ("FQ_fixes_B", "FQ 修对"), ("FQ_breaks_B", "FQ 改错")]:
        cs = s["cases"].get(key, [])
        if not cs: continue
        rows = [[c["item"], c["task"] + " / " + c["sub"], f"{c['dur']:.1f}", c["question"], "<br>".join(c["choices"]), c["gold"], " ".join(f"{k}:{v}" for k, v in c["pred"].items()), c["p0_group"], " ".join(f"{k}:{'一致' if v else '不一致'}" for k, v in c["consistent_over_rotations"].items())] for c in cs]
        both(f"<h3>{NAMES[t]}：{lab}（前 {len(cs)} 例）</h3>" + table(["题", "任务 / 子类", "时长 s", "题干", "选项", "gold", "各条件预测", "P0 分组", "旋转一致性"], rows), "")
# ============ 8 judgement ============
sec("8. 判断与交付")
q1 = []; q2 = []; q3 = []
for t in TAGS:
    p = P0[t]; s = SC[t]
    if p:
        sw = p["same_wrong_all"]; g = sw["groups"][tau]
        q1.append(f"{SHORT[t]}：增强 {100*g['support_up']:.0f}% / 减弱 {100*g['support_down']:.0f}%，同为正 {100*sw['frac_both_pos']:.0f}%，中位 ΔS {sw['dS_median']:+.3f}，翻转还差中位 {sw['gap_to_flip_median']:.2f}，gold 排名上升仅 {100*sw['gold_rank_improved']:.0f}%")
    if s:
        c = s["comparisons"]
        q2.append(f"{SHORT[t]}：FQ−B {d2(c['FQ-B']['delta_pp']) if 'FQ-B' in c else '未运行'}，FQ−RQ {d2(c['FQ-RQ']['delta_pp']) if 'FQ-RQ' in c else '未运行'}，L−FQ {d2(c['L-FQ']['delta_pp']) if 'L-FQ' in c else '未运行'}，L−RR {d2(c['L-RR']['delta_pp']) if 'L-RR' in c else '未运行'}，L−LS {d2(c['L-LS']['delta_pp']) if 'L-LS' in c else '未运行'}；{failing_links(t)}")
        vB = s["conditions"].get("B"); vL = s["conditions"].get("L"); vF = s["conditions"].get("FQ")
        if vB and vL: q3.append(f"{SHORT[t]}：L 相对 B 音频编码 ×2，decoder token {vB['mean_tokens']:.0f}→{vL['mean_tokens']:.0f}，前向 {1000*vB['mean_forward_sec']:.0f}→{1000*vL['mean_forward_sec']:.0f} ms，显存 {f2(vB['peak_mem_GB'])}→{f2(vL['peak_mem_GB'])} GB，换来 L−B {d2(c['L-B']['delta_pp']) if 'L-B' in c else '未运行'} pp" + (f"；FQ 仅 +{vF['mean_tokens']-vB['mean_tokens']:.0f} token，换来 FQ−B {d2(c['FQ-B']['delta_pp'])} pp" if vF and "FQ-B" in c else ""))
both(f"""<ol>
<li><b>有没有潜在支持？</b> {'；'.join(q1) if q1 else '未运行'}。支持存在但微弱、不特异（ΔS、ΔM 同为正的比例低于"增强"比例），且离翻转还远。</li>
<li><b>能否被重新计算利用？</b> {'；'.join(q2) if q2 else '未运行'}。</li>
<li><b>是否值得增加推理成本？</b> {'；'.join(q3) if q3 else '未运行'}。</li>
</ol>
<p><b>决定。</b>{' '.join(overall)}</p>
<h3>交付物与复现</h3>
<ul><li><code>config.json</code> 预注册（条件、主比较、统计、种子）；预注册提交 {prereg}；当前代码 {ver}。</li>
<li><code>results/pred_&lt;tag&gt;.jsonl</code> 逐题逐排列预测（评分前落盘）；<code>results/score_&lt;tag&gt;.json</code> 原始统计；<code>results/p0_&lt;tag&gt;.json</code>、<code>p0_rows_&lt;tag&gt;.npz</code>；<code>results/audit.json</code>、<code>smoke_&lt;tag&gt;.json</code>、<code>mech_&lt;tag&gt;.json</code>、<code>manifest.json</code>（运行清单：每个条件的行数、耗时、显存、代码版本）。</li>
<li><code>cache/cond_&lt;tag&gt;_&lt;cond&gt;.npz</code> 原始字母 logits（不入库）。</li>
<li>一键复现：<code>./run_all.sh</code>；断点恢复：<code>run_conditions.py --tag &lt;tag&gt;</code> 自动跳过已完成条件、从 partial 检查点续跑；单模型：<code>TAGS=voxtral ./run_chain.sh</code>。</li>
<li>未运行条件：{'; '.join(f'{SHORT[t]}: ' + (', '.join(unrun[t]) if unrun[t] else '无') for t in TAGS)}。</li></ul>""",
     "\n1. **有没有潜在支持？** " + ("；".join(q1) if q1 else "未运行") + "\n2. **能否被重新计算利用？** " + ("；".join(q2) if q2 else "未运行") + "\n3. **是否值得增加推理成本？** " + ("；".join(q3) if q3 else "未运行") + f"\n\n**决定。** {' '.join(overall)}\n\n复现：`./run_all.sh`；断点恢复 `run_conditions.py --tag <tag>`。未运行：" + "; ".join(f"{SHORT[t]}: " + (", ".join(unrun[t]) if unrun[t] else "无") for t in TAGS) + "\n")
CSS = """body{font-family:'Noto Sans CJK SC','PingFang SC','Microsoft YaHei',sans-serif;max-width:1500px;margin:20px auto;padding:0 20px;color:#222;line-height:1.5}
table{border-collapse:collapse;font-size:12.5px;margin:8px 0 14px 0}th,td{border:1px solid #ddd;padding:4px 7px;text-align:left;vertical-align:top}th{background:#f4f6f8}
.note{color:#555;font-size:12.5px}.missing{color:#b00;font-weight:bold}.box{background:#f7f9fc;border:1px solid #dde3ea;border-radius:8px;padding:12px 18px}h2{border-bottom:2px solid #257de0;padding-bottom:4px;margin-top:34px}details{margin:8px 0}summary{cursor:pointer;color:#257de0}"""
html = f"<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'><title>TFO-03 Knowing What to Listen For</title><style>{CSS}</style></head><body><h1>TFO-03｜Knowing What to Listen For</h1><p class='note'>提前知道问题，再听一次，能否提取更有用的声学证据？ MMAU test-mini 1,000 题 × 全部循环排列 = 3,974 行 / 模型；P0 用 TFO-01 缓存；P1/P2 条件为本轮新跑。</p>" + "\n".join(H) + "</body></html>"
open(os.path.join(ROOT, "REPORT.html"), "w").write(html)
open(os.path.join(ROOT, "SUMMARY.md"), "w").write("# TFO-03｜Knowing What to Listen For — 摘要\n\n" + "\n".join(m for m in M if m))
print("REPORT.html", len(html) // 1024, "KB; unrun:", unrun)
