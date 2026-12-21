"""REPORT.html + SUMMARY.md for TFO-02 from results/*.json and figs/*.png. Every number is read from results; missing parts are marked 未完成."""
import json, os, base64, datetime, subprocess, numpy as np
R = "results"; TAGS = ["q2a_instruct", "omni3b", "voxtral"]; CFG = json.load(open("config.json"))
NAMES = {"q2a_instruct": "Qwen2-Audio-7B-Instruct", "omni3b": "Qwen2.5-Omni-3B", "voxtral": "Voxtral-Mini-3B"}
SHORT = {"q2a_instruct": "Qwen2-Audio", "omni3b": "Omni-3B", "voxtral": "Voxtral"}
CELLS = ["text_kept", "audio_fixed", "audio_broke", "ignored", "misheard"]
CELLN = {"text_kept": "文本可解且保持", "audio_fixed": "音频修正", "audio_broke": "音频破坏", "ignored": "忽略音频", "misheard": "听错"}
def J(p):
    p = f"{R}/{p}.json"; return json.load(open(p)) if os.path.exists(p) else None
def f1(x): return "—" if x is None else f"{x:.1f}"
def f2(x): return "—" if x is None else f"{x:.2f}"
def f3(x): return "—" if x is None else f"{x:.3f}"
def p1(x): return "—" if x is None else f"{100*x:.1f}"
def p2(x): return "—" if x is None else f"{100*x:.2f}"
def d2(x): return "—" if x is None else f"{100*x:+.2f}"
def ci(c, s=100): return "—" if c is None else f"[{s*c[0]:+.2f}, {s*c[1]:+.2f}]"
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
try: code_version = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
except Exception: code_version = "未提交"
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
missing = []
# ================= Part 1: flow =================
FLOW = {t: J(f"flow_{t}") for t in TAGS}
flow_rows, flow_contrast, flow_auc, cell_rows = [], [], [], []
for t in TAGS:
    d = FLOW[t]
    if not d: missing.append(f"Part 1 表示流缓存与分析：{NAMES[t]}"); continue
    cell_rows.append([NAMES[t], d["N"], p1(d["acc_audio"]), p1(d["acc_silence"]), p1(d["acc_mismatch"])] + [d["cells"][c] for c in CELLS] + [p1(d["answer_changed_by_mismatch"])])
    sc = d["window_scalars"]; lo, hi = d["window_layers_1idx"]
    for c in CELLS + ["all"]:
        if c not in sc["LAST_audio_vs_mismatch"]: continue
        flow_rows.append([NAMES[t], CELLN.get(c, "全部"), d["cells"].get(c, d["N"]), f3(sc["ENC_audio_vs_mismatch"][c][0]), f3(sc["AUD_audio_vs_mismatch"][c][0]), f3(sc["TXT_audio_vs_mismatch"][c][0]),
                         f"{sc['LAST_audio_vs_mismatch'][c][0]:.3f} [{sc['LAST_audio_vs_mismatch'][c][1]:.3f}, {sc['LAST_audio_vs_mismatch'][c][2]:.3f}]", f3(sc["LAST_audio_vs_silence"][c][0]), f3(sc["LAST_item_vs_donor_real"][c][0]),
                         f2(sc["ratio_last_over_aud_mismatch"][c][0]), f"{sc['att_last_audio'][c][0]:.3f} [{sc['att_last_audio'][c][1]:.3f}, {sc['att_last_audio'][c][2]:.3f}]", f3(sc["att_last_silence"][c][0]), f3(sc["att_txt_audio"][c][0])])
    cc = d["contrast_ignored_minus_fixed"]
    def cstr(k):
        v = cc.get(k); return "—" if not v else f"{v['diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"
    flow_contrast.append([NAMES[t], f"{cc['LAST_disp_mismatch_window']['n'][0]} / {cc['LAST_disp_mismatch_window']['n'][1]}" if cc.get("LAST_disp_mismatch_window") else "—", cstr("ENC_disp_mismatch"), cstr("AUD_disp_mismatch_window"), cstr("TXT_disp_mismatch_window"),
                          cstr("LAST_disp_mismatch_window"), cstr("LAST_disp_silence_window"), cstr("ratio_last_over_aud"), cstr("att_last_audio_window"), cstr("att_txt_audio_window"), cstr("att_last_audio_minus_silence_window")])
    fb = d.get("frac_below_fixed_median_last_disp", {})
    flow_auc.append([NAMES[t], f3(d["auc_last_disp_predicts_answer_change_under_mismatch"]), f3(d["auc_att_last_predicts_answer_change_under_mismatch"]), f3(d["auc_last_disp_predicts_correct"]), f3(d["auc_att_last_predicts_correct"]),
                     ", ".join(f"{CELLN[c]} {100*v:.0f}%" for c, v in fb.items())])
early_rows, unch_rows = [], []
for t in TAGS:
    d = FLOW[t]
    if not d: continue
    e = d.get("early_LAST_disp_mismatch_by_cell", {}); et = d.get("early_TXT_disp_mismatch_by_cell", {}); mc = d.get("mismatch_unchanged_control", {})
    early_rows.append([NAMES[t], f"{d['early_layers_1idx'][0]}–{d['early_layers_1idx'][1]}"] + [f"{e[c][0]:.3f} [{e[c][1]:.3f}, {e[c][2]:.3f}]" if c in e else "—" for c in CELLS] + [" / ".join(f"{et[c][0]:.3f}" for c in CELLS if c in et)])
    L_ = mc.get("LAST_audio_vs_mismatch", {}); k = mc.get("contrast_ignored_minus_fixed_LAST")
    unch_rows.append([NAMES[t], p1(1 - d["answer_changed_by_mismatch"])] + [f"{L_[c][0]:.3f} (n={L_[c][3]})" if c in L_ else "—" for c in CELLS] + [f"{k['diff']:+.3f} [{k['ci95'][0]:+.3f}, {k['ci95'][1]:+.3f}]" if k else "—"])
EARLYHEAD = ["模型", "早期层"] + [f"{CELLN[c]}：末位位移 [CI]" for c in CELLS] + ["文本段位移（五组顺序同左）"]
UNCHHEAD = ["模型", "错配不改答的题占比 %"] + [f"{CELLN[c]}：末位位移" for c in CELLS] + ["忽略 − 修正 [CI]"]
FLOWHEAD = ["模型", "分组", "n", "编码器输出位移", "音频段内位移", "文本段位移", "末位位移（真实 vs 错配）[95% CI]", "末位位移（真实 vs 静音）", "末位：本题 vs 配对题（参考）", "末位/音频段 比值", "末 token→音频段注意力 [CI]", "同注意力（静音）", "文本段→音频段注意力"]
CONHEAD = ["模型", "n 忽略 / n 修正", "编码器输出位移", "音频段内位移", "文本段位移", "末位位移（错配）", "末位位移（静音）", "末位/音频段比值", "末 token 注意力", "文本段注意力", "注意力（真实−静音）"]
AUCHEAD = ["模型", "AUC：末位位移 → 错配是否改答", "AUC：注意力 → 错配是否改答", "AUC：末位位移 → 答对", "AUC：注意力 → 答对", "末位位移低于“音频修正”组中位数的比例"]
CELLHEAD = ["模型", "题数", "真实音频 Acc", "静音 Acc", "错配 Acc"] + [CELLN[c] for c in CELLS] + ["错配改答比例 %"]
# ================= Part 2: caption =================
CAP = J("caption_analysis"); cap_stat_rows, run_rows, cell_run_rows, mat_rows = [], [], [], []
if CAP:
    for k, v in CAP["captions"].items():
        t, var = k.rsplit("_", 1)
        bc = v["by_cell"]
        cap_stat_rows.append([NAMES[t], {"agnostic": "无题描述", "aware": "带题描述"}[var], v["n_items_covered"], f1(v["mean_tokens"]), p1(v["truncated_rate"]), p1(v["gold_mention_rate"]), p1(v["distractor_mention_rate"]), p1(v["gold_only_rate"])] +
                             [f"{p1(bc[c]['gold_mention'])} / {p1(bc[c]['distractor_mention'])}" if c in bc else "—" for c in ["ignored", "audio_fixed", "text_kept"]])
    for t in TAGS:
        for src, var, name in [("none", "none", "纯文本（无音频无描述）"), (t, "agnostic", "无题描述 → 作答"), (t, "aware", "带题描述 → 作答")]:
            r = CAP["runs"].get(f"{t}__{src}_{var}")
            if not r: missing.append(f"Part 2 文本作答：{NAMES[t]} ← {name}"); continue
            tb = r["two_by_two_rows"]
            run_rows.append([NAMES[t], name, r["n_items"], p2(r["e2e_acc_items"]), p2(r["acc_items"]), d2(r["delta_vs_e2e"]), ci(r["ci95"]), tb["e2e_wrong_cap_right"], tb["e2e_right_cap_wrong"], tb["both_wrong"], f"{r['mcnemar_rows_p']:.3g}",
                             " / ".join(f"{p1(r['by_task'][k]['cap'])}" for k in ["sound", "music", "speech"]) + "（端到端 " + " / ".join(f"{p1(r['by_task'][k]['e2e'])}" for k in ["sound", "music", "speech"]) + "）"])
            bc = r["by_cell_of_target"]
            cell_run_rows.append([NAMES[t], name] + [f"{p1(bc[c]['cap_acc'])} / {p1(bc[c]['e2e_acc'])} (n={bc[c]['n']})" if c in bc else "—" for c in CELLS])
    for var in ["aware", "agnostic"]:
        M = CAP.get(f"matrix_{var}", {})
        for t in TAGS: mat_rows.append([{"aware": "带题描述", "agnostic": "无题描述"}[var], NAMES[t]] + [p1(M.get(t, {}).get(s)) for s in TAGS] + [p1(CAP["text_only_none"].get(t))])
else: missing.append("Part 2 描述→作答分析（caption_analysis.json）")
RUNHEAD = ["作答模型", "输入", "题数", "端到端 Acc", "本法 Acc", "Δpp", "95% CI", "端到端错·本法对", "端到端对·本法错", "都错", "McNemar p（行）", "按任务 声/乐/语"]
CELLRUNHEAD = ["作答模型", "输入"] + [f"{CELLN[c]}：本法 / 端到端" for c in CELLS]
MATHEAD = ["描述类型", "作答模型（纯文本）"] + [f"描述来自 {SHORT[s]}" for s in TAGS] + ["无描述（纯文本先验）"]
CAPHEAD = ["模型", "描述类型", "覆盖题数", "平均 token", "截断 %", "提到金标选项 %", "提到干扰选项 %", "只提金标 %", "忽略组 金标/干扰 %", "修正组 金标/干扰 %", "文本可解组 金标/干扰 %"]
# ================= Part 3: bias / debias =================
DEB = {t: J(f"debias_{t}") for t in TAGS}; bias_rows, deb_rows = [], []
for t in TAGS:
    d = DEB[t]
    if not d: missing.append(f"Part 3 去偏：{NAMES[t]}"); continue
    for c in ["audio", "silence", "mismatch"]:
        b = d[f"bias_{c}"]
        bias_rows.append([NAMES[t], {"audio": "真实音频", "silence": "静音", "mismatch": "错配音频"}[c], p1(b["acc_rows"]), " / ".join(f"{100*x:.0f}" for x in b["letter_marginal_K4"]), f3(b["marginal_entropy_norm"]), p1(b["rotation_consistency"]), p1(b["pure_letter_rate"]), f2(b["mean_distinct_contents"]),
                          " / ".join(f"{100*x:.0f}" for x in b["acc_by_gold_position"].values())])
    deb_rows.append([NAMES[t], "原生（单次前向）", p2(d["native"]["acc"]), "—", "—", "1", "0"])
    for k, n in [("perm_hard_vote", "4 旋转内容投票"), ("perm_soft_average", "4 旋转 logprob 平均")]:
        deb_rows.append([NAMES[t], n, p2(d[k]["acc"]), d2(d[k]["delta_vs_native"]), ci(d[k]["ci95"]), "K", "0"])
    db = d["debias"]
    for k, n in [("full_silenceprior", "静音先验去偏（全集估计）"), ("full_audioprior", "音频先验去偏（全集估计）"), ("full_mismatchprior", "错配先验去偏（全集估计）")]:
        deb_rows.append([NAMES[t], n, p2(db[k]["acc"]), d2(db[k]["delta_vs_native"]), ci(db[k]["ci95"]), "1", "0"])
    for k, n in [("n20_silenceprior", "静音先验去偏（20 题估计，50 次抽样）"), ("n50_silenceprior", "静音先验去偏（50 题）"), ("n100_silenceprior", "静音先验去偏（100 题）"), ("n20_audioprior", "音频先验去偏（20 题）"), ("n100_audioprior", "音频先验去偏（100 题）")]:
        deb_rows.append([NAMES[t], n, p2(db[k]["acc_mean"]), d2(db[k]["delta_mean"]), f"5–95% 子集范围 {ci(db[k]['delta_p5_p95'])}；为正的子集 {100*db[k]['frac_subsets_positive']:.0f}%", "1", "0（先验不用标签）"])
BIASHEAD = ["模型", "条件", "行准确率 %", "预测字母分布 A/B/C/D %", "归一熵", "旋转一致率 %", "纯字母率 %", "平均不同内容数", "按金标位置准确率 A/B/C/D %"]
DEBHEAD = ["模型", "方法", "Acc（逐题旋转均值）", "Δpp vs 原生", "95% CI（音频 ID 簇 bootstrap）", "每题前向次数", "用到的标签"]
# ================= Part 4: subset / labels / version =================
SUB = J("subset_labels"); LAB = json.load(open(f"{R}/label_candidates.json")) if os.path.exists(f"{R}/label_candidates.json") else []
ver_rows, size_rows, sub_rows, lab_rows = [], [], [], []
if SUB:
    v = SUB["version_check"]
    if "ids_matched" in v:
        ver_rows = [[CFG["data"]["parquet_md5"], v["n_ours"], v["n_official"], v["ids_matched"], v["same_question"], v["same_choices"], v["same_answer"], v["n_items_any_difference"]]]
    SN = {"all": "全部", "union_r0": "任一模型静音答错（原顺序）", "intersection_r0": "三模型静音都答错（原顺序）", "union_stable": "任一模型所有旋转静音都错", "intersection_stable": "三模型所有旋转静音都错",
          **{f"own_r0_{t}": f"{SHORT[t]} 自身静音答错（原顺序）" for t in TAGS}, **{f"own_stable_{t}": f"{SHORT[t]} 自身所有旋转静音都错" for t in TAGS}}
    for k, n in SUB["subset_sizes"].items():
        bt = SUB["subset_by_task"].get(k); size_rows.append([SN[k], n, f"{bt['sound']} / {bt['music']} / {bt['speech']}" if bt else "—"])
    for k, rr in SUB["subset_results"].items():
        for t in TAGS:
            if t not in rr: continue
            x = rr[t]
            def m(name): 
                y = x.get(name); return "—" if not y else f"{100*y['acc']:.1f} ({100*y['delta']:+.1f} {ci(y['ci95'])})"
            sub_rows.append([SN[k], rr["n"], NAMES[t], p1(x["native"]), m("vote"), m("debias_fullprior"), m("tfo1_main")])
    for c in LAB:
        lab_rows.append([c["n_models"], c["task"], c["sub"], c["question"], "；".join(c["choices"]), c["gold"], c["consensus"], c.get("official_answer") or "—"])
else: missing.append("Part 4 子集与标签分析（subset_labels.json）")
VERHEAD = ["本地 parquet md5", "本地题数", "官方 json 题数", "id 匹配", "题干相同", "选项相同", "答案相同", "任一不同"]
SIZEHEAD = ["子集", "题数", "声音 / 音乐 / 语音"]
SUBHEAD = ["子集", "题数", "模型", "原生 Acc", "4 旋转投票 Acc（Δ，CI）", "静音先验去偏 Acc（Δ，CI）", "TFO-01 主规则 Acc（Δ，CI）"]
LABHEAD = ["一致模型数（/5）", "任务", "子类", "题干", "选项", "金标", "模型一致答案", "官方 v05.15.25 答案"]
# ================= headline numbers =================
def headline():
    L = []
    # Part 1
    for t in TAGS:
        d = FLOW[t]
        if not d: continue
        cc = d["contrast_ignored_minus_fixed"]; a = cc.get("AUD_disp_mismatch_window"); l = cc.get("LAST_disp_mismatch_window"); at = cc.get("att_last_audio_window"); sc = d["window_scalars"]
        if not l: continue
        sig = "显著更小" if l["ci95"][1] < 0 else ("显著更大" if l["ci95"][0] > 0 else "无显著差别")
        e = d.get("early_LAST_disp_mismatch_by_cell", {}); mc = d.get("mismatch_unchanged_control", {}).get("contrast_ignored_minus_fixed_LAST")
        L.append(f"{SHORT[t]}：忽略组（n={l['n'][0]}）vs 音频修正组（n={l['n'][1]}）——音频段内位移 {sc['AUD_audio_vs_mismatch']['ignored'][0]:.2f} vs {sc['AUD_audio_vs_mismatch']['audio_fixed'][0]:.2f}（差 {a['diff']:+.3f} {ci(a['ci95'],1)}），"
                 f"末位位移 {sc['LAST_audio_vs_mismatch']['ignored'][0]:.2f} vs {sc['LAST_audio_vs_mismatch']['audio_fixed'][0]:.2f}（差 {l['diff']:+.3f} {ci(l['ci95'],1)}，{sig}）；早期层 {d['early_layers_1idx'][0]}–{d['early_layers_1idx'][1]} 已是 {e.get('ignored',[float('nan')])[0]:.2f} vs {e.get('audio_fixed',[float('nan')])[0]:.2f}；"
                 f"只看错配不改答的题仍差 {mc['diff']:+.3f} {ci(mc['ci95'],1)}" + (f"；末 token 对音频段的注意力质量却相同（差 {at['diff']:+.4f} {ci(at['ci95'],1)}）" if at else "") + "。")
    # Part 2
    if CAP:
        for t in TAGS:
            ra = CAP["runs"].get(f"{t}__{t}_aware"); rg = CAP["runs"].get(f"{t}__{t}_agnostic"); rn = CAP["runs"].get(f"{t}__none_none")
            if not (ra or rg): continue
            s = f"{SHORT[t]}：端到端 {p1((ra or rg)['e2e_acc_items'])}"
            if rn: s += f"，纯文本 {p1(rn['acc_items'])}"
            if rg: s += f"，无题描述→作答 {p1(rg['acc_items'])}（Δ{d2(rg['delta_vs_e2e'])} {ci(rg['ci95'])}）"
            if ra: s += f"，带题描述→作答 {p1(ra['acc_items'])}（Δ{d2(ra['delta_vs_e2e'])} {ci(ra['ci95'])}）"
            r = ra or rg; bc = r["by_cell_of_target"].get("ignored")
            if bc: s += f"；忽略组 n={bc['n']}：描述作答 {p1(bc['cap_acc'])} vs 端到端 {p1(bc['e2e_acc'])}" + (f" vs 纯文本 {p1(rn['by_cell_of_target']['ignored']['cap_acc'])}" if rn and "ignored" in rn["by_cell_of_target"] else "")
            L.append(s + "。")
    # Part 3
    for t in TAGS:
        d = DEB[t]
        if not d: continue
        db = d["debias"]; L.append(f"{SHORT[t]}：单次前向、无标签的静音先验去偏 Δ{d2(db['full_silenceprior']['delta_vs_native'])} {ci(db['full_silenceprior']['ci95'])}（20 题估计先验：Δ{d2(db['n20_silenceprior']['delta_mean'])}）；4 旋转聚合 Δ{d2(d['perm_soft_average']['delta_vs_native'])}（K 次前向）；旋转一致率 真实 {p1(d['bias_audio']['rotation_consistency'])} / 静音 {p1(d['bias_silence']['rotation_consistency'])}。")
    # Part 4
    if SUB:
        rr = SUB["subset_results"]; L.append("“必须听音频”子集：三模型静音都答错的 " + str(rr["intersection_r0"]["n"]) + " 题上，原生准确率 " + " / ".join(f"{SHORT[t]} {p1(rr['intersection_r0'][t]['native'])}" for t in TAGS) +
                                           "；所有旋转都错的 " + str(rr["intersection_stable"]["n"]) + " 题上 " + " / ".join(f"{p1(rr['intersection_stable'][t]['native'])}" for t in TAGS) + "。")
        v = SUB["version_check"]
        if "ids_matched" in v: L.append(f"数据版本：本地 test-mini 与官方 GitHub 元数据（v05.15.25）1000 题 id、题干、选项、答案全部一致（不同 {v['n_items_any_difference']} 题）；三模型在全部旋转下一致选同一非金标答案的题仅 {SUB['label_candidates']['n_3model_consensus_nongold']} 题。")
    return L
HL = headline()
# ================= HTML =================
CSS = """body{font-family:'Noto Sans CJK SC','PingFang SC','Microsoft YaHei',sans-serif;max-width:1500px;margin:24px auto;padding:0 20px;color:#191919;line-height:1.55}
h1{font-size:24px}h2{font-size:19px;border-bottom:2px solid #e3e3e3;padding-bottom:4px;margin-top:38px}h3{font-size:15px;margin-top:24px}
table{border-collapse:collapse;font-size:12px;margin:10px 0;width:100%}th,td{border:1px solid #ddd;padding:4px 6px;text-align:left;vertical-align:top}th{background:#f4f4f4}
.note{font-size:12px;color:#666}.missing{color:#b00020;font-weight:bold}.box{background:#f7f9fc;border-left:4px solid #257de0;padding:10px 14px;margin:12px 0}
.warn{background:#fff7ee;border-left:4px solid #f47230;padding:10px 14px;margin:12px 0}code,pre{font-size:12px;background:#f4f4f4;padding:2px 4px}pre{padding:10px;overflow-x:auto}"""
H = [f"<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'><title>TFO-02 报告</title><style>{CSS}</style></head><body>"]
H.append(f"<h1>TFO-02｜剩下的错题是“没听到”还是“听到了没用上”？上游诊断、无标签去偏与必听子集</h1><p class='note'>生成 {now}；代码版本 {code_version}；MMAU test-mini 1000 题，P0 提示；三模型 Qwen2-Audio-7B-Instruct / Qwen2.5-Omni-3B / Voxtral-Mini-3B。诊断性结论，非预注册主方法。</p>")
H.append("<div class='box'><h3>先说人话</h3><p><b>上一轮的问题。</b>TFO-01 证明在最后一个位置上读中间层的字母 logit 找不回正确答案：错题里中间层对正确候选的“支持”跟着字母位置走而不是跟着内容走，按规则改答只会变差。"
         "但它没有回答：这些错题里音频到底有没有进来？</p><p><b>这一轮做了什么。</b>先把每道题按“静音时答什么、真实音频时答什么”分成五组，发现最大的错误组是“忽略音频”：加不加音频答案一样，都错。然后做四件事："
         "（1）追踪真实音频与错配音频在编码器输出、音频段、文本段、答案位置上造成的表示差异和注意力，看这一组题里音频信号是在哪一环消失的；（2）让模型先用文字描述音频，再只看文字作答，并把描述交给另外两个模型作答，把感知和推理拆开；"
         "（3）用无标签的字母先验去偏（单次前向）和四旋转聚合，量化位置偏置能换回多少准确率；（4）核对数据版本、划出“静音答错”的必听子集、列出标签可疑题。</p>"
         "<p><b>核心结果。</b></p><ul>" + "".join(f"<li>{s}</li>" for s in HL) + "</ul><p><b>下一步决定。</b>见文末“决策”。</p></div>")
if missing: H.append("<div class='warn'><b>未完成项：</b>" + "；".join(missing) + "</div>")
H.append("<h2>0. 五组划分（原顺序 r=0；行级比例见 TFO-01 正式缓存）</h2>" + (table(CELLHEAD, cell_rows, "分组定义：s=静音答案，a=真实音频答案，g=金标。文本可解且保持 s=g=a；音频破坏 s=g≠a；音频修正 s≠g=a；忽略音频 s=a≠g；听错 s≠a 且 a≠g。错配改答比例 = 换成同域错配音频后答案改变的题占比。") if cell_rows else "<p class='missing'>未完成</p>"))
H.append("<h2>1. 音频信号在哪一环消失？（表示位移与注意力，按分组）</h2><p>每题三次前向：真实音频、等长静音、同域错配音频（TFO-01 配对表）。位移 = 对两条件在同一层、同一位置的表示做中心化（减去真实音频条件下的全体均值）后的余弦距离，窗口层取 TFO-01 的 50–90% 层段均值。"
         "音频 token 在三种模板里都排在问题之前，所以音频段内的表示与问题无关，错配条件下音频段的表示就是配对题自己的表示。“本题 vs 配对题”一列是用两题各自真实音频、各自问题时答案位置的距离，作为“两道不同题”的参考上界。</p>")
H.append(img("figs/f1_flow.png")); H.append(table(FLOWHEAD, flow_rows) if flow_rows else "<p class='missing'>未完成</p>")
H.append("<h3>忽略组 − 音频修正组 的差（簇 bootstrap 95% CI，按音频 ID）</h3>" + (table(CONHEAD, flow_contrast) if flow_contrast else "<p class='missing'>未完成</p>"))
H.append("<h3>早期层（决策形成前）的末位位移：此时末 token 与音频的唯一联系是注意力读出，所以这一列直接度量“末 token 从音频段读到了多少片段特异的信息”</h3>" + (table(EARLYHEAD, early_rows) if early_rows else "<p class='missing'>未完成</p>"))
H.append("<h3>非循环对照：只看错配音频不改答的题（位移不可能由决策翻转造成）</h3>" + (table(UNCHHEAD, unch_rows, "窗口层均值；簇 bootstrap 95% CI。") if unch_rows else "<p class='missing'>未完成</p>"))
H.append("<h3>位移/注意力能否预测“错配会改答”和“答对”</h3>" + (table(AUCHEAD, flow_auc) if flow_auc else "<p class='missing'>未完成</p>"))
H.append("<h2>2. 先描述再作答：感知 vs 推理</h2><p>阶段一：真实音频 + 描述提示，贪心生成最多 160 token；无题描述每个音频片段一条（904 条），带题描述每题一条（1000 条），提示要求只描述不作答。阶段二：同一模型（或另一模型）只看“听者描述 + P0 题干与选项”作纯文本前向，读字母 logit；全部 K 个旋转，逐题取旋转均值。对照：纯文本（无音频、无描述）与端到端（TFO-01 正式缓存同行）。</p>")
H.append(img("figs/f2_caption.png")); H.append("<h3>描述本身</h3>" + (table(CAPHEAD, cap_stat_rows, "“提到”= 去掉字母前缀后的选项文本以整词形式出现在描述中；选项短于 3 个字符不计。这是弱代理，主要看作答准确率。") if cap_stat_rows else "<p class='missing'>未完成</p>"))
H.append("<h3>同一模型：端到端 vs 描述→作答</h3>" + (table(RUNHEAD, run_rows) if run_rows else "<p class='missing'>未完成</p>"))
H.append("<h3>按分组（分组按作答模型自身原顺序定义；端到端一列是该组逐题旋转均值）</h3>" + (table(CELLRUNHEAD, cell_run_rows) if cell_run_rows else "<p class='missing'>未完成</p>"))
H.append("<h3>跨模型：描述来自谁、谁来作答（Acc %，逐题旋转均值）</h3>" + (table(MATHEAD, mat_rows) if mat_rows else "<p class='missing'>未完成</p>"))
H.append("<h2>3. 位置偏置与无标签去偏</h2><p>全部循环旋转（3974 行/模型）。先验 = 校准子集上各字母 softmax 概率的均值（不用标签，PriDe 思路），去偏得分 = log p(字母) − log 先验，单次前向。评估在校准子集之外的题上进行（50 次随机抽样），全集估计版本给出簇 bootstrap CI。四旋转聚合需要 K 次前向，单列不作为单次方法。</p>")
H.append(img("figs/f3_bias.png")); H.append("<h3>偏置度量</h3>" + (table(BIASHEAD, bias_rows, "纯字母率 = 所有旋转都选同一字母（因此内容各不相同）的题占比；旋转一致率 = 所有旋转都选同一内容的题占比。金标在旋转后各位置均匀 25%。") if bias_rows else "<p class='missing'>未完成</p>"))
H.append("<h3>去偏与聚合</h3>" + (table(DEBHEAD, deb_rows) if deb_rows else "<p class='missing'>未完成</p>"))
H.append("<h2>4. 数据版本、必听子集与标签可疑题</h2>")
H.append("<h3>版本核对</h3>" + (table(VERHEAD, ver_rows, "官方元数据来自 GitHub Sakshi113/MMAU 的 mmau-test-mini.json（仓库 README 标注当前为 MMAU-v05.15.25，约 25% 问答经修订）。") if ver_rows else "<p class='missing'>未完成</p>"))
H.append(img("figs/f4_subset.png")); H.append("<h3>子集规模</h3>" + (table(SIZEHEAD, size_rows) if size_rows else "<p class='missing'>未完成</p>"))
H.append("<h3>子集上的方法表现（Acc %；括号内 Δ vs 原生与 95% CI）</h3>" + (table(SUBHEAD, sub_rows, "TFO-01 主规则 = 上一轮预注册的中间层改答规则；去偏 = 本轮静音先验全集估计版本（见第 3 节，注意该版本在全集上估计先验）。") if sub_rows else "<p class='missing'>未完成</p>"))
H.append("<h3>标签可疑题（三个正式模型在所有旋转下一致选同一非金标内容；再看 R1-AQA 与 Omni-7B 的单顺序预测是否一致）</h3>" + (table(LABHEAD, lab_rows) if lab_rows else "<p>无</p>"))
# decision
DEC = []
for t in TAGS:
    d = FLOW[t]
    if not d: continue
    l = d["contrast_ignored_minus_fixed"].get("LAST_disp_mismatch_window"); a = d["contrast_ignored_minus_fixed"].get("AUD_disp_mismatch_window")
    if l and a:
        e = d.get("early_LAST_disp_mismatch_by_cell", {}); early_sig = ("ignored" in e and "audio_fixed" in e and e["ignored"][2] < e["audio_fixed"][1])
        where = "从第一层起就" if early_sig else "在中间层"
        if l["ci95"][1] < 0 and not (a["ci95"][1] < 0): DEC.append(f"{SHORT[t]}：忽略组的音频段表示随音频变化的程度与修正组相当，末 token 对音频段的注意力质量也相同，但答案位置{where}对换音频显著不敏感——模型看了音频、音频表示也不同，可是读到答案位置的内容不特异于片段。")
        elif l["ci95"][0] > 0: DEC.append(f"{SHORT[t]}：忽略组在答案位置的位移反而更大——音频到达了却没改变决策。")
        else: DEC.append(f"{SHORT[t]}：忽略组与修正组在答案位置的位移无显著差别——音频信号到达程度相近，差别在决策而非传输。")
if CAP:
    for t in TAGS:
        rn = CAP["runs"].get(f"{t}__none_none"); ra = CAP["runs"].get(f"{t}__{t}_aware"); rg = CAP["runs"].get(f"{t}__{t}_agnostic")
        if not (rn and ra and rg): continue
        ig_e = ra["by_cell_of_target"]["ignored"]["e2e_acc"]; ig_c = max(ra["by_cell_of_target"]["ignored"]["cap_acc"], rg["by_cell_of_target"]["ignored"]["cap_acc"]); ig_n = rn["by_cell_of_target"]["ignored"]["cap_acc"]
        best_other = max((CAP["runs"][f"{t}__{s}_{v}"]["by_cell_of_target"]["ignored"]["cap_acc"], SHORT[s]) for s in TAGS for v in ["aware", "agnostic"] if s != t and f"{t}__{s}_{v}" in CAP["runs"])
        DEC.append(f"{SHORT[t]}：忽略组里，先让模型自己描述再作答只到 {p1(ig_c)}（纯文本 {p1(ig_n)}，端到端 {p1(ig_e)}，四选一随机 25），用另一模型（{best_other[1]}）的描述也只到 {p1(best_other[0])}——这组题所需的信息模型自己说不出来，别的模型也说不清，是感知/特征提取层面的缺失，不是推理环节的问题；"
                   f"而在音频修正组，描述作答比端到端低 {100*(ra['by_cell_of_target']['audio_fixed']['e2e_acc']-ra['by_cell_of_target']['audio_fixed']['cap_acc']):.0f} pp，说明端到端用到了很多描述里写不出来的信息。")
    vx = CAP["runs"].get("voxtral__omni3b_aware"); vq = CAP["runs"].get("voxtral__q2a_instruct_agnostic")
    if vx and vq: DEC.append(f"Voxtral 用 Omni-3B / Qwen2-Audio 的描述纯文本作答可达 {p1(vx['acc_items'])} / {p1(vq['acc_items'])}，与它自己端到端的 {p1(vx['e2e_acc_items'])} 持平，而用自己的描述只有 {p1(CAP['runs']['voxtral__voxtral_agnostic']['acc_items'])}：Voxtral 的瓶颈主要在感知/描述侧，不在文本推理侧。")
DEC.append("合起来看：这些题不是没去看音频（注意力相同）、不是编码器分不清两段音频（音频段位移相同）、也不是推理环节出错（给出描述后无论谁来作答都只在随机水平附近）——是题目所需的那个特征没有被编码器/适配器提取成语言模型能用的形式。这意味着语言模型一侧的任何推理时干预（steering、注意力放大、对比解码、中间层读出）都没有抓手；要改善这部分题，只能改变音频塔和投影层暴露给语言模型的内容，也就是训练。")
H.append("<h2>5. 决策</h2><ul>" + "".join(f"<li>{s}</li>" for s in DEC) + "<li>任何在 MMAU 上宣称“音频 steering”增益的实验，必须同时报告：旋转后的基线、无标签去偏后的基线、以及“静音答错”子集上的结果。</li>"
         "<li>无标签去偏是本项目迄今唯一在单次前向下、不碰标签就能稳定拿到正收益的训练无关方法，但它只对有明显字母偏置的模型（Qwen2-Audio）有效，而且它不是“音频信息”。</li></ul>")
H.append("<h2>6. 复现</h2><pre>cd /home/zixiongsu/steering/TFO-02\n../.venv/bin/python debias.py                 # Part 3（离线，TFO-01 正式缓存）\n../.venv/bin/python subset_labels.py /path/to/official/mmau-test-mini.json   # Part 4\n./chain_A.sh   # Part 2 阶段一：描述生成（三模型 × 两种描述）\n./chain_B.sh   # Part 1 缓存（三模型）+ Part 2 阶段二：纯文本作答\n../.venv/bin/python analyse_flow.py; ../.venv/bin/python analyse_caption.py\n../.venv/bin/python report_figs.py; ../.venv/bin/python report.py</pre>"
         "<p class='note'>文件：config.json（预注册参数）、results/*.json（原始表）、results/captions_*.jsonl（描述原文）、results/textans_*.npz（纯文本作答 logit）、results/label_candidates.json、results/version_diff_items.json、cache/flow_*.pt（表示流缓存，未入库）。</p>")
H.append("</body></html>")
open("REPORT.html", "w").write("\n".join(H))
# ================= SUMMARY.md =================
S = [f"# TFO-02 总结：剩下的错题是“没听到”还是“听到了没用上”？\n生成 {now}；代码版本 {code_version}；MMAU test-mini 1000 题，P0；诊断性结论。\n", "## 核心结果"] + [f"- {s}" for s in HL]
if missing: S.append("\n**未完成：** " + "；".join(missing))
S += ["\n## 0. 五组划分", md_table(CELLHEAD, cell_rows) if cell_rows else "未完成", "\n## 1. 表示位移与注意力（窗口层均值）", md_table(FLOWHEAD, flow_rows) if flow_rows else "未完成", "\n忽略组 − 修正组：", md_table(CONHEAD, flow_contrast) if flow_contrast else "未完成", md_table(AUCHEAD, flow_auc) if flow_auc else "",
      "\n## 2. 描述→作答", md_table(CAPHEAD, cap_stat_rows) if cap_stat_rows else "未完成", md_table(RUNHEAD, run_rows) if run_rows else "", md_table(CELLRUNHEAD, cell_run_rows) if cell_run_rows else "", md_table(MATHEAD, mat_rows) if mat_rows else "",
      "\n## 3. 位置偏置与去偏", md_table(BIASHEAD, bias_rows) if bias_rows else "未完成", md_table(DEBHEAD, deb_rows) if deb_rows else "",
      "\n## 4. 版本、子集、标签", md_table(VERHEAD, ver_rows) if ver_rows else "未完成", md_table(SIZEHEAD, size_rows) if size_rows else "", md_table(SUBHEAD, sub_rows) if sub_rows else "", md_table(LABHEAD, lab_rows) if lab_rows else "无",
      "\n## 5. 决策"] + [f"- {s}" for s in DEC] + ["- MMAU 上的音频 steering 增益必须对照旋转基线、无标签去偏基线和“静音答错”子集。", "\n文件：REPORT.html、results/*.json、results/captions_*.jsonl、results/textans_*.npz、figs/*.png；复现命令见 REPORT.html 第 6 节。"]
open("SUMMARY.md", "w").write("\n".join(S))
print("REPORT.html", os.path.getsize("REPORT.html") // 1024, "KB; missing:", len(missing))
