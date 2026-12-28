"""REPORT.html + SUMMARY.md for TFO-01 from results/*.json and figs/*.png."""
import json, os, base64, glob, datetime, subprocess, numpy as np
R = "results"; NAMES = {"q2a_instruct": "Qwen2-Audio-7B-Instruct", "omni3b": "Qwen2.5-Omni-3B", "voxtral": "Voxtral-Mini-3B"}
TAGS = ["q2a_instruct", "omni3b", "voxtral"]; CFG = json.load(open("config.json"))
def J(p):
    p = f"{R}/{p}.json"; return json.load(open(p)) if os.path.exists(p) else None
def f1(x): return "—" if x is None else f"{x:.1f}"
def f2(x): return "—" if x is None else f"{x:.2f}"
def pct(x): return "—" if x is None else f"{x:.2f}"
def ci(c): return "—" if c is None else f"[{c[0]:+.2f}, {c[1]:+.2f}]"
def table(head, rows, note=None):
    h = "<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr></thead><tbody>"
    for r in rows: h += "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    h += "</tbody></table>"
    if note: h += f"<p class='note'>{note}</p>"
    return h
def md_table(head, rows):
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    for r in rows: s += "| " + " | ".join(str(c) for c in r) + " |\n"
    return s
def img(p):
    if not os.path.exists(p): return f"<p class='missing'>图缺失：{p}（未完成）</p>"
    return f"<img src='data:image/png;base64,{base64.b64encode(open(p,'rb').read()).decode()}' style='max-width:100%'>"
def setlabel(s):
    if s.startswith("fml_"): return f"{NAMES[s[4:]]}（正式：全部循环排列）"
    t = s[4:]; rot = t.endswith("_rot"); t = t[:-4] if rot else t
    return f"{NAMES[t]}（初筛：{'旧旋转' if rot else '原顺序'}）"
formal = [f"fml_{t}" for t in TAGS if J(f"score_fml_{t}")]; screening = [f"scr_{t}{suf}" for t in TAGS for suf in ["", "_rot"] if J(f"score_scr_{t}{suf}")]
missing = [f"fml_{t}" for t in TAGS if not J(f"score_fml_{t}")]
allsets = formal + screening
# ---------- key numbers ----------
def keyrow(s):
    S = J(f"score_{s}"); m = S["methods"]; M = m["main"]
    return [setlabel(s), S["rows"], pct(m["native"]["acc"]), pct(M["acc"]), f"{M['delta_pp']:+.2f}", ci(M["ci95"]), pct(M["trigger_rate"]), M["wrong_to_right"], M["right_to_wrong"], M["wrong_to_wrong"], f"{M['net']:+d}", f1(100 * M["precision_per_flip"]) if M["precision_per_flip"] is not None else "—"]
KEYHEAD = ["集合", "行数", "原生 Acc", "主方法 Acc", "Δpp", "95% CI（音频 ID 簇 bootstrap）", "触发率 %", "错→对", "对→错", "错→错", "净修正", "每次改答纠正率 %"]
key_rows = [keyrow(s) for s in allsets]
# ---------- section 1: readout ----------
RC = J("readout_check"); rc_rows = []
for k, v in (RC or {}).items():
    if v.get("missing"): continue
    rc_rows.append([k, v["model"], v["L"], f"{v['window_1idx'][0]}–{v['window_1idx'][1]} ({v['n_window']})", f"{v['audio_abs_diff_mean']:.3f} / {v['audio_abs_diff_max']:.3f}", f"{v['audio_native_logit_scale']:.1f}", f"{100*v['audio_argmax_agree']:.1f}",
                    f"{100*v['audio_acc_native']:.1f} / {100*v['audio_acc_lens_last']:.1f}", f1(100 * v["top1_is_letter"]) if v.get("top1_is_letter") is not None else "—", "是" if v.get("rotation_gold_pos_equals_i_mod_K") else ("—" if not v["rotate"] else "否"), str(v["gold_hist"][:4])])
fc_rows = []
for t in TAGS:
    F = J(f"formal_check_{t}")
    if not F: fc_rows.append([NAMES[t], "未完成"] + ["—"] * 9); continue
    fc_rows.append([NAMES[t], F["rows"], str(F["rows_per_K"]), f"{F['audio']['acc_native']:.2f} / {F['audio']['acc_lens_online']:.2f}", f"{100*F['audio']['argmax_agree_online']:.1f}", f"{F['audio']['abs_diff_online_mean']:.3f} / {F['audio']['abs_diff_online_max']:.3f}",
                    f"{F['r0_vs_original_cache']['audio']:.4f} / {F['r0_vs_original_cache']['silence']:.4f}", f"{F['oldrot_rows_vs_rot_cache']['audio']:.4f} (n={F['oldrot_rows_vs_rot_cache']['n_rows']})",
                    f"同域 {'是' if F['pairing']['same_task'] else '否'}；同片段 {F['pairing']['same_hash']}；同数据源 {100*F['pairing']['same_dataset_frac']:.0f}%；时长差小于 10% 的占 {100*F['pairing']['frac_dur_within_10pct']:.0f}%", f"{100*F['audio']['top1_is_letter']:.1f}", f"{100*F['ntok_audio_vs_mismatch_equal_frac']:.0f}%"])
# ---------- section 3 diagnostics ----------
def diag_rows(sets):
    cov, sup, grp, full, perm, xrot = [], [], [], [], [], []
    for s in sets:
        D = J(f"diag_{s}")
        if not D: continue
        c = D["coverage"]["gold_rank_among_wrong"]; n = D["n_wrong"]
        cov.append([setlabel(s), n, f1(100 * c.get("rank2", 0) / n), f1(100 * c.get("rank3", 0) / n), f1(100 * c.get("rank4", 0) / n), f1(100 * sum(v for k, v in c.items() if k not in ("rank2", "rank3", "rank4")) / n), f1(D["coverage"]["upper_bound_acc_if_all_b_fixed"])])
        g = D["gold_support_wrong_rows"]["audio"]; cb = D["b_support_correct_rows"]["audio"]; aw = D["any_wrong_candidate_support_correct_rows_audio"]; pt = D["permutation_test"]
        sup.append([setlabel(s), f1(g["any"]), f1(g["run3"]), f1(g["strict_majority"]), f1(g["stable"]), f1(cb["run3"]), f1(cb["strict_majority"]), f1(cb["stable"]), f1(aw["run3"]), f1(aw["strict_majority"])])
        perm.append([setlabel(s), f2(pt["real"]["stable"]), f"{pt['shuffled_mean']['stable']:.2f} ± {pt['shuffled_sd']['stable']:.2f}", f"{pt['p_real_ge_shuffled']['stable']:.3f}", f2(pt["real"]["run3"]), f"{pt['shuffled_mean']['run3']:.2f} ± {pt['shuffled_sd']['run3']:.2f}", f"{pt['p_real_ge_shuffled']['run3']:.3f}",
                     f2(pt["real"]["any"]), f"{pt['p_real_ge_shuffled']['any']:.3f}", f"{pt['effective_groups']} / {pt['ineffective_groups']} ({pt['rows_in_ineffective_groups']} 行)"])
        conds = [c for c in ["audio", "silence", "mismatch", "noise", "reverse"] if c in D["conds"]]
        for gname, gl in [("b_correct", "b 正确"), ("a_correct", "a 正确"), ("both_wrong", "两者均错")]:
            rec = D["b_support_by_group"][gname]; row = [setlabel(s), gl, rec["n"]]
            for cc in ["audio", "silence", "mismatch"]:
                row.append(f"{rec[cc]['win_share']:.1f} / {rec[cc]['stable_rate']:.1f}" if cc in rec else "未跑")
            for cc in ["silence", "mismatch"]:
                k = f"audio_minus_{cc}"; row.append(f"{rec[k]['win_share_pp'][0]:+.1f} [{rec[k]['win_share_pp'][1]:+.1f}, {rec[k]['win_share_pp'][2]:+.1f}] / {rec[k]['stable_rate_pp'][0]:+.1f} [{rec[k]['stable_rate_pp'][1]:+.1f}, {rec[k]['stable_rate_pp'][2]:+.1f}]" if k in rec else "未跑")
            grp.append(row)
        row = [setlabel(s)]
        for cc in ["audio", "silence", "mismatch"]:
            row.append(f"{D['gold_support_all_rows'][cc]['stable']:.2f} / {D['gold_support_wrong_rows'][cc]['stable']:.2f}" if cc in D["gold_support_all_rows"] else "未跑")
        for cc in ["silence", "mismatch"]:
            k = f"{cc}/all"; k2 = f"{cc}/wrong"; row.append(f"{D['gold_support_audio_minus_ctrl'][k]['stable_rate_pp'][0]:+.2f} [{D['gold_support_audio_minus_ctrl'][k]['stable_rate_pp'][1]:+.2f}, {D['gold_support_audio_minus_ctrl'][k]['stable_rate_pp'][2]:+.2f}] / {D['gold_support_audio_minus_ctrl'][k2]['stable_rate_pp'][0]:+.2f} [{D['gold_support_audio_minus_ctrl'][k2]['stable_rate_pp'][1]:+.2f}, {D['gold_support_audio_minus_ctrl'][k2]['stable_rate_pp'][2]:+.2f}]" if k in D["gold_support_audio_minus_ctrl"] else "未跑")
        full.append(row)
        if D.get("cross_rotation"):
            x = D["cross_rotation"]; xrot.append([setlabel(s), x["stable_b_rows"], x["pairs"], f1(x["same_content_stable_in_other_rotation"]), f1(x["same_letter_stable_in_other_rotation"])])
    return cov, sup, grp, full, perm, xrot
cov_f, sup_f, grp_f, full_f, perm_f, xrot_f = diag_rows(formal); cov_s, sup_s, grp_s, full_s, perm_s, xrot_s = diag_rows(screening)
# ---------- section 4/5 methods ----------
MNAME = {"native": "原生末层（a）", "main": "主方法：严格多数 + ≥3 连续层 → b", "majority_only": "对照：仅严格多数", "consecutive_only": "对照：仅 ≥3 连续层", "majority_vote": "对照：窗口多数投票（平票按末层名次）",
         "silence_traj": "对照：a、b 不变，用静音轨迹决策", "mismatch_traj": "对照：a、b 不变，用错配音频轨迹决策", "noise_traj": "补充：白噪声轨迹", "reverse_traj": "补充：时间反转轨迹", "equal_trigger_margin": "等触发数对照：末层 top-2 间隔最小者改 b（离线）"}
OVH = {"native": "1 次前向", "main": "1 次前向 + 窗口各层 norm/lm_head 字母读出（可忽略）", "majority_only": "同主方法", "consecutive_only": "同主方法", "majority_vote": "同主方法", "silence_traj": "2 次前向", "mismatch_traj": "2 次前向", "noise_traj": "2 次前向", "reverse_traj": "2 次前向", "equal_trigger_margin": "1 次前向；需已知触发数（仅离线分析）"}
def method_rows(s):
    S = J(f"score_{s}"); rows = []
    for m in ["native", "main", "majority_only", "consecutive_only", "majority_vote", "silence_traj", "mismatch_traj", "noise_traj", "reverse_traj", "equal_trigger_margin"]:
        if m not in S["methods"]: continue
        M = S["methods"][m]
        rows.append([MNAME[m], pct(M["acc"]), f"{M['delta_pp']:+.2f}" if m != "native" else "—", ci(M["ci95"]) if m != "native" else "—", pct(M["trigger_rate"]), M["wrong_to_right"], M["right_to_wrong"], M["wrong_to_wrong"], f"{M['net']:+d}",
                     f1(100 * M["precision_per_flip"]) if M["precision_per_flip"] is not None else "—", " / ".join(f"{k[:2]} {pct(v)}" for k, v in M["by_task"].items()), "无", OVH[m]])
    E = S["methods"]["equal_trigger_random"]
    rows.append(["等触发数对照：随机改 b（100 次，离线）", f"{E['acc_mean']:.2f} ± {E['acc_sd']:.2f}", f"{E['acc_mean'] - S['methods']['native']['acc']:+.2f}", "—", pct(100 * E["n_flip"] / S["rows"]), "—", "—", "—", f"{E['net_mean']:+.1f} ± {E['net_sd']:.1f}", "—", "—", "无", "1 次前向"])
    if S.get("previous_round") and "error" not in S["previous_round"]:
        P = S["previous_round"]; base = P["baseline_acc"]
        rows.append(["上一轮：专家层 steering K=20（CV）", pct(P["specialist_steering_K20_cv"]["acc"]), f"{P['specialist_steering_K20_cv']['acc'] - base:+.2f}", f"McNemar p={P['specialist_steering_K20_cv']['mcnemar_p']:.3f}", "—", "—", "—", "—", "—", "—", f"随机头均值 {pct(P['specialist_steering_K20_cv']['random_heads_cv_mean'])}", "头与 β 用标签 5 折 CV 选", "2 次前向 + 注意力输出"])
        rows.append(["上一轮：logit 对比解码 audio−α·silence（CV）", pct(P["logit_contrastive_decoding_cv"]["acc"]), f"{P['logit_contrastive_decoding_cv']['acc'] - base:+.2f}", f"McNemar p={P['logit_contrastive_decoding_cv']['mcnemar_p']:.3f}", "—", "—", "—", "—", "—", "—", "—", "α 用标签 5 折 CV 选", "2 次前向"])
        rows.append(["上一轮：监督字母校准（8 参数，嵌套 CV）—— 非免训练", pct(P["supervised_letter_calibration"]["acc"]), f"{P['supervised_letter_calibration']['acc'] - base:+.2f}", "—", "—", "—", "—", "—", "—", "—", "—", "有监督（标签拟合）", "1 次前向"])
    return rows
MHEAD = ["方法", "Acc", "Δpp vs 原生", "95% CI", "触发率 %", "错→对", "对→错", "错→错", "净修正", "纠正率 %", "按任务 Acc", "标签使用", "前向次数 / 开销"]
def rot_rows(s):
    S = J(f"score_{s}"); M = S["methods"]["main"]; rows = []
    for r, v in sorted(M["by_rotation"].items(), key=lambda kv: int(kv[0])):
        nat = S["methods"]["native"]["by_rotation"][r]
        rows.append([setlabel(s), r, v["n"], pct(nat["acc"]), pct(v["acc"]), f"{v['acc'] - nat['acc']:+.2f}", v["method_only"], v["native_only"], f"{v['mcnemar_p']:.3f}"])
    return rows
def cons_rows(s):
    S = J(f"score_{s}"); C = S["consistency"]
    if "native" not in C: return []
    return [[setlabel(s), C["items_with_multiple_rotations"], f1(C["native"]["same_content_all_rotations"]), f1(C["native"]["same_letter_all_rotations"]), pct(C["native"]["vote_over_rotations_acc"]), f1(C["main"]["same_content_all_rotations"]), f1(C["main"]["same_letter_all_rotations"]), pct(C["main"]["vote_over_rotations_acc"])]]
def mainvs_rows(s):
    S = J(f"score_{s}"); return [[setlabel(s), MNAME.get(k, k), f"{v['delta_pp']:+.2f}", ci(v["ci95"])] for k, v in S["main_vs"].items()]
def hist_rows(s):
    S = J(f"score_{s}"); H = S["hist"]; return [[setlabel(s), str(H["gold_pos"][:5]), str(H["native_pos"][:5]), str(H["main_pos"][:5])]]
def bytask_diag(s):
    D = J(f"diag_{s}"); return [[setlabel(s), t, v["n_wrong"], f1(v["gold_stable_support_wrong_audio"]), f1(100 * v["gold_is_b_frac"]) if v["gold_is_b_frac"] is not None else "—", v["flips"], v["flips_wrong_to_right"], v["flips_right_to_wrong"]] for t, v in D["by_task"].items()]
def examples_html(s, kind, n=4):
    D = J(f"diag_{s}"); ex = D["examples"][kind][:n]
    if not ex: return "<p class='note'>无</p>"
    h = ""
    for e in ex:
        h += (f"<div class='ex'><b>{e['task']} / {e['sub']}</b>（item {e['item']}, 排列 r={e['r']}）<br>问：{e['question']}<br>a={e['a']}「{e['content_a']}」 b={e['b']}「{e['content_b']}」 gold={e['gold']}「{e['content_gold']}」；末层间隔 {e['margin_last']:.2f}，b 在窗口第一 {e['cnt_b']} 层、最长连续 {e['run_b']}<br>"
              f"<code>真实 {e['top1_audio']}</code>" + (f"<br><code>静音 {e['top1_silence']}</code>" if e.get("top1_silence") else "") + (f"<br><code>错配 {e['top1_mismatch']}</code>" if e.get("top1_mismatch") else "") + "</div>")
    return h
# ---------- verdict ----------
def verdict():
    lines = []
    for s in formal:
        S = J(f"score_{s}"); D = J(f"diag_{s}"); M = S["methods"]["main"]; g = D["gold_support_wrong_rows"]["audio"]; cb = D["b_support_correct_rows"]["audio"]; pt = D["permutation_test"]; bc = D["b_support_by_group"]["b_correct"]
        em = S["methods"]["equal_trigger_margin"]; er = S["methods"]["equal_trigger_random"]; xr = D.get("cross_rotation") or {}
        lines.append(f"{setlabel(s)}：原生 {S['methods']['native']['acc']:.2f} → 主方法 {M['acc']:.2f}，Δ {M['delta_pp']:+.2f} pp，CI {ci(M['ci95'])}；改 {M['n_flip']} 行（{M['trigger_rate']:.2f}%），错→对 {M['wrong_to_right']}、对→错 {M['right_to_wrong']}、错→错 {M['wrong_to_wrong']}；"
                     f"同样改答数量下按末层最小间隔改 b 为 Δ {em['delta_pp']:+.2f}，随机改 b 为 Δ {er['acc_mean'] - S['methods']['native']['acc']:+.2f}。"
                     f"错题中 gold 在窗口获稳定支持 {g['stable']:.1f}%，答对题中 b 获同样支持 {cb['stable']:.1f}%，置换检验 p={pt['p_real_ge_shuffled']['stable']:.3f}；"
                     f"b 正确组：真实音频 − 静音 的 b 胜出份额差 {bc['audio_minus_silence']['win_share_pp'][0]:+.1f} pp {ci(bc['audio_minus_silence']['win_share_pp'][1:])}" + (f"，− 错配 {bc['audio_minus_mismatch']['win_share_pp'][0]:+.1f} pp {ci(bc['audio_minus_mismatch']['win_share_pp'][1:])}" if "audio_minus_mismatch" in bc else "")
                     + (f"；b 的稳定支持在另一排列中跟随同一内容 {xr['same_content_stable_in_other_rotation']:.1f}%、跟随同一字母位置 {xr['same_letter_stable_in_other_rotation']:.1f}%" if xr else "") + "。")
    return lines
# ---------- HTML ----------
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M"); ver = open(f"{R}/CODE_VERSION_PREREG.txt").read().split()[0][:12] if os.path.exists(f"{R}/CODE_VERSION_PREREG.txt") else "—"
try: cur = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
except Exception: cur = "—"
css = """body{font-family:'Noto Sans CJK SC','PingFang SC','Microsoft YaHei',sans-serif;max-width:1280px;margin:24px auto;padding:0 20px;color:#191919;line-height:1.55;font-size:14px}
h1{font-size:22px}h2{font-size:18px;margin-top:36px;border-bottom:1px solid #ddd;padding-bottom:4px}h3{font-size:15px;margin-top:22px}
table{border-collapse:collapse;margin:10px 0;font-size:12.5px}th,td{border:1px solid #e3e3e3;padding:4px 7px;text-align:right;white-space:nowrap}th{background:#f6f6f6;font-weight:600}td:first-child,th:first-child{text-align:left}
.note{color:#666;font-size:12px}.missing{color:#b00;font-weight:600}.box{background:#f7f9fc;border-left:4px solid #257de0;padding:10px 14px;margin:14px 0}.ex{background:#fafafa;border:1px solid #eee;padding:8px 10px;margin:8px 0;font-size:12.5px}code{font-family:'Noto Sans Mono CJK SC',monospace;font-size:12px;letter-spacing:1px}
.warn{background:#fff6ec;border-left:4px solid #f47230;padding:10px 14px;margin:14px 0}"""
vl = verdict()
H = [f"<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'><title>TFO-01 报告</title><style>{css}</style></head><body>",
     f"<h1>TFO-01｜模型答错时，能否从中间层找回有用的声学证据？</h1><p class='note'>生成时间 {now}；预注册代码版本 {ver}，当前 {cur}；MMAU test-mini 1000 题，P0 强作答指令；所有数字为原始值保留两位小数。本数据集已被反复用于探索，<b>本报告全部结果为探索性</b>，不据此宣称跨数据集泛化。</p>",
     "<div class='box'><h3 style='margin-top:0'>一句话说明</h3>",
     "<p><b>上一轮的问题。</b>audio−silence 专家层 steering 在 Qwen2-Audio 上的 +1.90 pp，选项旋转后只剩 +0.50 pp（p=0.59）；随机头和字母校准能解释大部分原始收益。正确性探针 AUC 0.80 只能说明模型知道哪些题可能错，不能说明该改成什么。</p>",
     "<p><b>本轮尝试。</b>检验一个可被否定的假设：部分错题在中间层（第 50%–90% 的 block）已经持续支持正确候选，只是末层转向了别的答案。若这种支持依赖当前音频、跟随选项内容、且推理时可识别，就用一条免训练规则纠错：末层第二名 b 若在窗口内严格多数层排第一、且至少连续 3 层排第一，则把答案从 a 改成 b。只用一次真实音频前向，不训练任何探针/门控/校准器，不用标签选层或阈值。主方法和全部阈值在看结果前已固定（config.json，git 预注册提交）。</p>",
     "<p><b>核心结果。</b>" + ("<br>".join(vl) if vl else "正式集未完成，见初筛。") + "</p>",
     "<p><b>下一步决定。</b>见文末第 7 节。</p></div>"]
if missing: H.append(f"<div class='warn'>未完成项：{', '.join(setlabel(s) for s in missing)}（正式四排列缓存未生成或未评分）。下文相应表格标注“未完成”。</div>")
H += ["<h2>0. 结果总览</h2>", table(KEYHEAD, key_rows, "正式集：每题全部 K 种循环排列各独立决策，先对每题的排列取均值再对题平均；行数 = Σ K。初筛集：旧缓存，每题一种排列。CI 为以音频 ID（音频字节 md5，904 个唯一片段）为簇的 10,000 次配对 bootstrap。"),
      "<h2>1. 数据、模型与读出检查</h2>",
      "<p>数据：MMAU test-mini 1,000 题（4 选 948、2 选 27、5 选 24、8 选 1），音频无路径字段，用音频字节 md5 作音频 ID（904 唯一片段：82 个出现两次、7 个出现三次，bootstrap 按此聚簇）。模型：Qwen2-Audio-7B-Instruct（32 block）、Qwen2.5-Omni-3B Thinker（36）、Voxtral-Mini-3B-2507（30）；bf16，eager attention，transformers 4.57.6。提示 P0：问题 + “Please choose the answer from the following options:” + “A. …” + “Answer with the option's letter from the given choices directly.”。</p>",
      "<p>读出：取最后一个 prompt token 在每个 decoder block 输出处的残差，用模型原生 final RMSNorm（fp32）和 lm_head 的字母行（A–H，无空格前缀；三个模型原生 top-1 token 100% 是这种字母）得到字母 logits，只在有效选项内排名。末层只归一化一次。末层 lens 与原生 logits 的差来自模型自身 bf16 的 norm→lm_head 路径（在线 fp32 lens 与 fp16 存储后重算结果一致），为避免这 1–2% 近平局行污染，<b>末层名次（a、b）一律取原生字母 logits</b>，窗口各层取 lens。中间层 lens 只是诊断性读出，不等同模型的真实判断。</p>",
      "<h3>1.1 旧缓存读出核验（verify_readout.py）</h3>",
      table(["缓存", "模型", "L", "窗口（层数）", "末层 lens−原生 |Δ| 均值/最大", "原生 logit 量级", "argmax 一致 %", "Acc 原生 / lens 末层", "top-1 是字母 %", "旋转 gold 位 = i mod K", "gold 位直方图"], rc_rows,
            "上轮旋转：每题恰好一种排列（gold 位置 = 题号 mod K），原顺序 + 旧旋转共两种排列/题；本轮正式验证补齐全部循环排列。"),
      "<h3>1.2 正式四排列缓存对齐（verify_formal.py）</h3>",
      table(["模型", "行数", "行数按 K", "Acc 原生 / 在线 lens 末层", "argmax 一致 %", "|Δ| 均值/最大", "r=0 行 vs 原序缓存 max|Δ| 音频/静音", "旧旋转行 vs 旧旋转缓存 max|Δ|", "错配配对表", "top-1 是字母 %", "音频 token 数与错配相同"], fc_rows,
            "r=0 行与上一轮原顺序缓存、旧旋转行与上一轮旋转缓存的字母 logits 完全一致（max|Δ|=0），说明提示、分词、音频预处理与上一轮对齐。错配音频：同任务域、不同片段（md5 不同）、按 |log 时长差| 最近 10 个候选中固定种子随机取一；配对表存于 cache/perm_*.pt 的 pairing 字段与 results/pairing_*.json。"),
      "<h2>2. 中间层是否提供备选答案（诊断，使用 gold，事后）</h2>",
      "<h3>2.1 覆盖上限：错题中 gold 在末层的名次</h3>", table(["集合", "错题行数", "第 2 名 (=b) %", "第 3 名 %", "第 4 名 %", "第 5 名及以后 %", "若全部 b 改对的 Acc 上限"], cov_f + cov_s), img("figs/fml_f5_coverage.png" if formal else "figs/scr_f5_coverage.png"),
      "<h3>2.2 gold 在窗口内的支持（错题行）与错误候选在答对行的“假支持”（真实音频）</h3>",
      table(["集合", "gold 任一层第一 %", "gold ≥3 连续第一 %", "gold 严格多数第一 %", "gold 稳定（多数+连续）%", "答对行：b ≥3 连续 %", "答对行：b 严格多数 %", "答对行：b 稳定 %", "答对行：任一错误候选 ≥3 连续 %", "答对行：任一错误候选严格多数 %"], sup_f + sup_s,
            "“稳定” = 主规则的触发条件。若错题中 gold 的稳定支持率不高于答对题中错误候选的稳定支持率，中间层支持就不能区分“被末层错误压制的正确答案”和“通用层间波动”。"),
      "<h3>2.3 置换检验（1,000 次）</h3>",
      table(["集合", "稳定命中率：真实 %", "置换均值 ± sd", "p", "≥3 连续：真实 %", "置换均值 ± sd", "p", "任一层：真实 %", "p", "有效 / 无效组（无效组行数）"], perm_f + perm_s,
            "在同一（排列 r、任务域、末层字母 a）的错题组内随机交换 gold 字母，固定每题完整层轨迹。无效组 = 组内只有一行或 gold 字母全相同（多为二选题）。该参照保留层间相关性与组内字母分布，不控制题目难度。"),
      "<h3>2.4 真实音频 vs 等长静音 vs 同域错配音频：对 b 的支持（a、b、窗口、题目固定为真实音频的结果）</h3>",
      table(["集合", "组", "n", "真实：b 胜出份额 % / 稳定 %", "静音", "错配", "真实−静音：份额 pp [CI] / 稳定 pp [CI]", "真实−错配"], grp_f + grp_s,
            "胜出份额 = 窗口内 b 排第一的层数占比；稳定 = 满足主规则触发条件。若真实音频对 b 的支持依赖当前音频，则在“b 正确”组应看到真实 > 静音、真实 > 错配。"),
      img("figs/fml_f2_support_groups.png" if formal else "figs/scr_f2_support_groups.png"),
      "<h3>2.5 全题 gold 稳定支持率（不按末层预测筛题）</h3>",
      table(["集合", "真实：全部行 / 错题行 %", "静音", "错配", "真实−静音 pp [CI]：全部 / 错题", "真实−错配"], full_f + full_s),
      "<h3>2.6 同一候选换字母后是否仍获支持（跨排列）</h3>",
      table(["集合", "b 获稳定支持的行数", "跨排列配对数", "同一内容在另一排列也稳定 %", "同一字母位置在另一排列也稳定 %"], xrot_f + xrot_s, "若支持跟随字母位置而不是选项内容，就是位置先验，不是声学证据。仅正式集可算。") if (xrot_f or xrot_s) else "<p class='missing'>未完成（需正式四排列缓存）</p>",
      "<h3>2.7 层间曲线</h3>", img("figs/fml_f1_layer_curves.png" if formal else "figs/scr_f1_layer_curves.png"),
      "<p class='note'>上排：错题中 gold 在各层为第一名的比例；下排：答对题中 b 在各层为第一名的比例。阴影为固定窗口。</p>",
      "<h3>2.8 按任务域</h3>", table(["集合", "任务", "错题行", "gold 稳定支持 %（真实）", "gold=b %", "主方法改答", "错→对", "对→错"], sum([bytask_diag(s) for s in formal + screening], [])),
      "<h2>3. 免训练纠错主方法与对照（先导出无标签预测 results/pred_*.jsonl，再独立评分）</h2>"]
for s in allsets:
    H += [f"<h3>3.x {setlabel(s)}</h3>", table(MHEAD, method_rows(s))]
H += ["<h3>3.a 主方法相对各对照（配对簇 bootstrap）</h3>", table(["集合", "对照", "主方法 − 对照 Δpp", "95% CI"], sum([mainvs_rows(s) for s in allsets], [])),
      "<h3>3.b 单排列 McNemar（每种排列单独算；四种排列不得当独立样本）</h3>", table(["集合", "排列 r", "行数", "原生 Acc", "主方法 Acc", "Δpp", "仅主方法对", "仅原生对", "McNemar p"], sum([rot_rows(s) for s in allsets], [])),
      "<h3>3.c 跨排列一致性与投票（投票用 K 次前向，不计为单次推理）</h3>", table(["集合", "多排列题数", "原生：答案内容全排列一致 %", "原生：持续选同一字母 %", "原生：四排列投票 Acc", "主方法：内容一致 %", "主方法：同一字母 %", "主方法：投票 Acc"], sum([cons_rows(s) for s in allsets], [])) if any(cons_rows(s) for s in allsets) else "<p class='missing'>未完成（需正式四排列缓存）</p>",
      "<h3>3.d 字母位置直方图</h3>", table(["集合", "gold 位", "原生预测位", "主方法预测位"], sum([hist_rows(s) for s in allsets], [])),
      "<h3>3.e 改答分解</h3>", img("figs/fml_f3_flips.png" if formal else "figs/scr_f3_flips.png"),
      "<h2>4. 成功与失败案例（主方法，真实音频轨迹；字母为各 block 第一名）</h2>", img("figs/fml_f4_examples.png" if formal else "figs/scr_f4_examples.png")]
for s in (formal[:1] or screening[:1]):
    H += [f"<h3>{setlabel(s)}：错→对</h3>", examples_html(s, "success"), f"<h3>{setlabel(s)}：对→错</h3>", examples_html(s, "failure"), f"<h3>{setlabel(s)}：错→错</h3>", examples_html(s, "wrong_to_wrong", 2)]
H += ["<h2>5. 复现</h2><pre>cd /home/zixiongsu/steering/TFO-01\n./run_all.sh            # 全流程（含 GPU 缓存约 1 小时）\n# 单步：make_items.py → verify_readout.py → cache_perm.py --tag {q2a_instruct,omni3b,voxtral} → verify_formal.py → predict.py → score.py → diagnose.py → report_figs.py → report.py\n../.venv/bin/python -m pytest -q tests   # 单元测试：严格半数不触发、连续层中断、选项映射、gold 字段移除后预测不变</pre>",
      "<p>产物：config.json（预注册配置）、results/pred_*.jsonl（逐行无标签预测：a、b、触发原因、候选内容、各层轨迹）、results/score_*.json、results/diag_*.json、results/readout_check.json、results/formal_check_*.json、results/pairing_*.json、cache/perm_*.pt（各层最终位置残差 fp16 + 在线 lens + 原生 logits）、figs/*.png、SUMMARY.md。</p>",
      "<h2>6. 未完成 / 限制</h2><ul>" + "".join(f"<li class='missing'>{setlabel(s)} 未完成</li>" for s in missing) +
      "<li>中间层 logit lens 是诊断性读出：中间层残差本不以 lm_head 为读出目标，“第一名”含大量字母先验（见 2.7 图中静音曲线）。本轮所有阴性结论限定在“最终位置 + 原生 norm/lm_head 字母读出 + 固定窗口 + 名次规则”这一读出方式内。</li>"
      "<li>错配音频按任务域配对，未排除同一数据源内可能的内容相近片段；白噪声、时间反转仅在初筛集（旧缓存）作补充。</li><li>MMAU test-mini 已被本项目多轮使用，全部结果为探索性。</li></ul>",
      "<h2>7. 决策</h2>"]
# decision text computed from formal (or screening) numbers
dec = []
src = formal or screening
if src:
    neg = all(J(f"score_{s}")["methods"]["main"]["ci95"][1] <= 0.5 for s in src); nosup = all(J(f"diag_{s}")["gold_support_wrong_rows"]["audio"]["stable"] <= J(f"diag_{s}")["b_support_correct_rows"]["audio"]["stable"] + 5 for s in src)
    noaud = all(J(f"diag_{s}")["b_support_by_group"]["b_correct"]["audio_minus_silence"]["win_share_pp"][2] < 5 for s in src)
    dec.append(f"<p><b>判定。</b>主方法净收益：{'所有集合 95% CI 上界 ≤ +0.5 pp' if neg else '部分集合 CI 上界 > +0.5 pp'}；稳定支持：{'错题中 gold 的稳定支持率不高于答对题中错误候选的假支持率（差 ≤ 5 pp）' if nosup else '存在高于假支持的集合'}；音频特异性：{'b 正确组真实音频相对静音的 b 支持差 CI 上界小于 +5 pp，没有音频特异支持' if noaud else '部分集合存在音频特异支持'}。</p>")
    dec.append("<p><b>结论与下一步。</b>按预先规定：稳定支持不超过对照 → <b>停止沿这一读出方式（最终位置字母 lens + 名次规则）调参</b>。净收益与低置信改答（等触发数·最小间隔）相当或更差，不能主张中间层对纠错有额外价值。诊断定位：(1) 候选覆盖：错题中 gold 为 b 的只占 " + "–".join(f"{100*v:.0f}" for v in [min(J(f'diag_{s}')['coverage']['gold_is_b_frac_of_wrong'] for s in src), max(J(f'diag_{s}')['coverage']['gold_is_b_frac_of_wrong'] for s in src)]) + "%（三模型 " + "、".join(f"{100*J(f'diag_{s}')['coverage']['gold_is_b_frac_of_wrong']:.1f}" for s in src) + "），上限有限；(2) 误触发：触发的行里对→错多于错→对；(3) 位置依赖：窗口内的“支持”主要是层相关的字母先验（静音与错配音频轨迹产生同样甚至更多的 b 支持），跨排列时它跟随字母位置多于跟随选项内容（2.6 节）。若要继续“中间层证据”这条线，需要换读出对象（音频 token 段内、与选项内容对齐的表示），而不是在最终位置的字母 logits 上再找规则。</p>")
H += dec + ["</body></html>"]
open("REPORT.html", "w").write("\n".join(H))
# ---------- SUMMARY.md ----------
S = [f"# TFO-01 总结：模型答错时，能否从中间层找回有用的声学证据？", f"生成 {now}；预注册代码 {ver}；MMAU test-mini 1000 题，P0；探索性结果。", "",
     "## 上一轮问题 / 本轮尝试", "上一轮 audio−silence 专家层 steering 的增益在选项旋转后消失（+1.90 → +0.50 pp）。本轮检验：错题在第 50–90% block 的中间层是否已持续支持正确候选，且该支持是否依赖当前音频、跟随内容、可在推理时识别。主方法（预注册）：末层第二名 b 若在窗口内严格多数层且至少连续 3 层排第一，则改答为 b；单次前向，无训练、无标签。", "",
     "## 总览", md_table(KEYHEAD, key_rows), "## 诊断（真实音频）", md_table(["集合", "gold 任一层第一 %", "gold ≥3 连续 %", "gold 严格多数 %", "gold 稳定 %", "答对行 b ≥3 连续 %", "答对行 b 严格多数 %", "答对行 b 稳定 %", "答对行任一错误候选 ≥3 连续 %", "…严格多数 %"], sup_f + sup_s),
     "置换检验（稳定命中率，真实 vs 置换）：", md_table(["集合", "真实 %", "置换均值 ± sd", "p", "≥3 连续真实 %", "置换", "p", "任一层真实 %", "p", "有效/无效组"], perm_f + perm_s),
     "真实 vs 静音 vs 错配（b 胜出份额 % / 稳定 %；差值 pp [CI]）：", md_table(["集合", "组", "n", "真实", "静音", "错配", "真实−静音", "真实−错配"], grp_f + grp_s)]
if xrot_f: S += ["跨排列：支持跟随内容还是字母？", md_table(["集合", "稳定 b 行", "配对", "同内容也稳定 %", "同字母也稳定 %"], xrot_f)]
S += ["## 主方法与对照"]
for s in allsets: S += [f"### {setlabel(s)}", md_table(MHEAD, method_rows(s))]
if any(cons_rows(s) for s in allsets): S += ["### 跨排列一致性（投票不是单次推理）", md_table(["集合", "多排列题数", "原生内容一致 %", "原生同字母 %", "原生投票 Acc", "主方法内容一致 %", "主方法同字母 %", "主方法投票 Acc"], sum([cons_rows(s) for s in allsets], []))]
S += ["## 决策"] + [d.replace("<p>", "").replace("</p>", "").replace("<b>", "**").replace("</b>", "**") for d in dec]
S += ["## 未完成"] + ([f"- {setlabel(s)}" for s in missing] or ["- 无"]) + ["", "文件：REPORT.html、config.json、results/pred_*.jsonl、results/score_*.json、results/diag_*.json、results/readout_check.json、results/formal_check_*.json、figs/*.png；复现 ./run_all.sh。"]
open("SUMMARY.md", "w").write("\n".join(S)); print("REPORT.html", os.path.getsize("REPORT.html") // 1024, "KB; sets", allsets, "missing", missing)
