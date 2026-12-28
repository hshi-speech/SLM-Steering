"""REPORT.html + SUMMARY.md + DECISION.md for TFO-05 from results/*.json. Every number is read from results; unrun variants are marked 未运行."""
import sys, os, json, base64, datetime, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfo5.common import CFG, ROOT
R_ = os.path.join(ROOT, "results"); TAGS = CFG["models_run_order"]
NAMES = {"omni3b": "Qwen2.5-Omni-3B", "q2a_instruct": "Qwen2-Audio-7B-Instruct", "voxtral": "Voxtral-Mini-3B"}; SHORT = {"omni3b": "Omni-3B", "q2a_instruct": "Qwen2-Audio", "voxtral": "Voxtral"}
def J(n):
    p = os.path.join(R_, n + ".json"); return json.load(open(p)) if os.path.exists(p) else None
def f2(x): return "—" if x is None else f"{x:.2f}"
def d2(x): return "—" if x is None else f"{x:+.2f}"
def ci(c): return "—" if not c else f"[{c[0]:+.2f}, {c[1]:+.2f}]"
def pv(p): return "—" if p is None else (f"{p:.4f}" if p >= 1e-4 else f"{p:.1e}")
def yn(b): return "—" if b is None else ("是" if b else "否")
def table(head, rows, note=None):
    h = "<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>"
    return h + (f"<p class='note'>{note}</p>" if note else "")
def md_table(head, rows): return "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)
def img(p):
    p = os.path.join(ROOT, "figs", p); return f"<img src='data:image/png;base64,{base64.b64encode(open(p,'rb').read()).decode()}' style='max-width:100%'>" if os.path.exists(p) else f"<p class='missing'>图缺失 {os.path.basename(p)}</p>"
try:
    import subprocess; ver = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True).strip()
except Exception: ver = "uncommitted"
prereg = open(os.path.join(R_, "CODE_VERSION_PREREG.txt")).read().strip() if os.path.exists(os.path.join(R_, "CODE_VERSION_PREREG.txt")) else "—"
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M"); SC = {t: J(f"score_{t}") for t in TAGS}; HOLM = J("holm") or {}; MAN = J("manifest") or {}
M = CFG["methods"]
LAB = {"B_eager": "B（eager 注意力复跑）", "mata_main": "MATA 主：α=0.1，中间层按比例", "mata_a005": "MATA α=0.05", "mata_a02": "MATA α=0.2", "mata_lit": "MATA α=0.1，字面第 10–20 层", "mata_sil": "MATA 主 + 静音输入（基线 B_S）", "aad_a05": "AAD α=0.5（离线）", "aad_a10": "AAD α=1.0（离线；= 2z_B − z_B_S）",
       "tcd_main": "TCD 论文默认（S 自适应 W、λ，门控，正差）", "tcd_W8": "TCD W=8 ms，λ=1.5", "tcd_W30": "TCD W=30 ms，λ=1.5", "tcd_nogate": "TCD 无门控", "tcd_signed": "TCD 有符号差", "blur_only": "仅慢路径（模糊音频）作答",
       "vti_enc_a05_p075": "VTI 编码器全层 α=0.5 遮蔽 0.75（主）", "vti_enc_a02_p075": "VTI 编码器 α=0.2", "vti_enc_a10_p075": "VTI 编码器 α=1.0", "vti_enc_a05_p050": "VTI 编码器 α=0.5 遮蔽 0.5", "vti_proj_a05_p075": "VTI 投影层 α=0.5", "vti_proj_a02_p075": "VTI 投影层 α=0.2",
       "vti_enc_a01_p075": "VTI 编码器 α=0.1（事后补充）",
       "crop_XC_rel": "裁剪 XC：X Q Xcrop Q O（相对注意力，主）", "crop_C_rel": "裁剪 C：仅 Xcrop Q O", "crop_C_rand": "随机窗 C（对照）", "sink_neutralize": "sink 中和（LLM 输入高范数音频 token → 均值；预注册位点）",
       "sink_enc_last": "sink 中和·编码器末层输出（事后补充；离群帧 → 相邻帧均值）", "sink_enc_all": "sink 中和·编码器每层输出（事后补充）",
       "prompt_vote5": "5 提示程序投票（主）", "prompt_mean5": "5 提示程序均值 logprob", "prompt_elim": "提示：排除法", "prompt_acoustic": "提示：声学专家", "prompt_counterfactual": "提示：反事实", "prompt_P3": "提示：P3 格式"}
MAINS = [("MATA", "mata_main", "mata_sil"), ("AAD", "aad_a10", None), ("TCD", "tcd_main", None), ("VTI-audio", "vti_enc_a05_p075", None), ("crop", "crop_XC_rel", None), ("sink", "sink_neutralize", None), ("prompt_vote", "prompt_vote5", None)]
DEC_KEY = {"mata_main": "mata_main", "aad_a10": "aad_a1", "tcd_main": "tcd_main", "vti_enc_a05_p075": "vti_main", "crop_XC_rel": "crop_XC_rel", "sink_neutralize": "sink_neutralize", "prompt_vote5": "prompt_vote5"}
H, MD = [], []
def both(h, m=""): H.append(h); MD.append(m)
def sec(t, lv=2): both(f"<h{lv}>{t}</h{lv}>", f"\n{'#'*lv} {t}\n")
# ---------------- headline ----------------
lines = []; replicated = {}
for t in TAGS:
    s = SC[t]
    if not s: lines.append(f"<b>{NAMES[t]}</b>：未运行"); continue
    parts = []
    for fam, v, ctrl in MAINS:
        r = s["variants"].get(v)
        if not r: parts.append(f"{fam} 未运行"); continue
        d = s["decision"].get(DEC_KEY[v]) or {}; replicated[(t, fam)] = d.get("replicated_under_control")
        txt = f"{fam} {d2(r['delta_vs_B'])} {ci(r['ci95'])}（去偏后 {d2(r['delta_debiased'])}，静音答错子集 {d2(r['delta_sw_r0'])}"
        if ctrl and ctrl in s["variants"]: txt += f"，静音输入对照 {d2(s['variants'][ctrl]['delta_vs_B'])}"
        txt += "）" + ("，<b>受控复现成立</b>" if d.get("replicated_under_control") else ""); parts.append(txt)
    bar = s.get("bars_TFO04", {}).get("perm3_B", {}).get("delta_vs_B")
    lines.append(f"<b>{NAMES[t]}</b>：B {f2(s['B']['acc_item'])}；等预算基线三排列 B 聚合 {d2(bar)}。" + "；".join(parts) + "。")
n_rep = sum(1 for v in replicated.values() if v); n_tot = sum(1 for v in replicated.values() if v is not None)
verdict = (f"{n_tot} 个“方法 × 模型”主比较中 {n_rep} 个满足受控复现标准（去偏后仍优于 B、静音答错子集为正、静音对照无同等增益、不被三排列聚合压过）。" if n_tot else "尚无完整结果。")
both(f"""<div class='box'><h2 style='margin-top:0'>开头说明</h2>
<p><b>上一轮。</b>TFO-01～04 证明：语言模型侧的 steering、中间层纠正、问题前置 / 重听、声学仲裁规则都没有超出字母先验校正和普通置信度的净收益；唯一稳定有效的是选项排列聚合。文献里却有多篇免训练方法在 MMAU 上报告了 +1.5～+5.4 pp，它们大多用生成式评测、原始选项顺序、在 test-mini 上调超参。本轮把它们放到同一个受控协议下复现。</p>
<p><b>这轮做法。</b>七类方法、同一份 3,974 行（全部循环排列）、首 token 字母 logits、逐题等权：MATA（最后 token 对音频段的 pre-softmax 分数 ×(1+α)，α=0.1，中间层）、AAD（有/无音频对比解码，离线）、TCD（Hann 窗时间模糊慢路径 + 门控正差更新，论文默认超参）、VTI-audio（50 段无标签音频 × 20 个随机遮蔽副本的平均位移方向，加到编码器各层）、注意力引导的时间裁剪重编码（XC）、编码器 sink 中和、5 提示程序投票。每个变体都报告：原始 Δ、静音先验去偏后 Δ、静音答错子集 Δ、MATA 的静音输入对照，以及三排列 B 聚合这条等预算基线。主变体预先固定，21 个主比较一起 Holm。</p>
<p><b>事后补充（非预注册，Omni-3B 结果出来后加，标“事后”）。</b>(1) VTI 编码器 α=0.1：α=0.2 已为负、α≥0.5 崩溃，补上论文网格的下端；(2) 编码器内部的 sink 中和（末层 / 逐层）：预注册的 LLM 输入位点在 Omni 上找不到任何离群 token（范数被 LayerNorm 归一化），而编码器后段每个注意力分块都有一个约 20 倍范数的帧。这两项不进 Holm，只作探索性报告。</p>
<p><b>结果。</b></p><ul>{''.join(f'<li>{l}</li>' for l in lines)}</ul>
<p><b>判定。</b>{verdict}</p>
<p class='note'>代码 {ver}（预注册 {prereg}）；生成 {now}；全部为探索性结果。</p></div>""",
     "## 开头说明\n\n" + "\n".join("- " + l.replace("<b>", "**").replace("</b>", "**") for l in lines) + f"\n\n**判定。** {verdict}\n\n代码 {ver}（预注册 {prereg}）。\n")
# ---------------- per method tables ----------------
sec("1. 协议、基线与运行清单")
rows = []
for t in TAGS:
    s = SC[t]
    if not s: rows.append([NAMES[t], "未运行"] + ["—"] * 7); continue
    rows.append([NAMES[t], f2(s["B"]["acc_item"]), f2(s["B"]["acc_item_debiased"]), f2(s["B_S_acc_item"]), f"{s['B']['n_sw_r0']} / {s['B']['n_sw_stable']}", f"{f2(s['B']['acc_sw_r0'])} / {f2(s['B']['acc_sw_stable'])}", f2(s.get("B_eager_vs_B_argmax_agree_pct")), str(s["prior"]), " / ".join(f"{k} {d2(v['delta_vs_B'])}" for k, v in s.get("bars_TFO04", {}).items() if isinstance(v, dict) and "delta_vs_B" in v)])
hd = ["模型", "B 逐题", "B 去偏后", "B_S（静音）", "静音答错题数 r=0 / 全旋转", "B 在两子集上的准确率", "B_eager 与 B argmax 一致 %", "静音先验 A–D", "TFO-04 等预算基线 Δ vs B"]
both(table(hd, rows, "B 来自 TFO-03 缓存（sdpa）；MATA 需要 eager 注意力，故另跑 B_eager 作为同实现参照（差异为 bf16 噪声）。静音答错子集 = B 与 B_S 选同一错项。"), md_table(hd, rows))
rows = []
for t in TAGS:
    for k, v in MAN.items():
        if not k.startswith(t + "/"): continue
        rows.append([SHORT[t], k.split("/")[1], v["rows"], v["attn"], f"{1000*v['mean_forward_sec']:.0f}", f"{v['peak_mem_GB']:.1f}", f"{v['mean_tokens']:.0f} / {v['mean_audio_tokens']:.0f}", f"{100*v['first_token_letter_rate']:.1f}", v["finished"]])
both("<details><summary>运行清单（manifest）</summary>" + table(["模型", "变体", "行", "注意力实现", "前向 ms", "峰值显存 GB", "token / 音频 token", "首 token 字母率 %", "完成时间"], rows) + "</details>", "")
sec("2. 各方法结果")
both(img("f1_delta.png"), "![delta](figs/f1_delta.png)")
def var_rows(vs):
    rows = []
    for t in TAGS:
        s = SC[t]
        for v in vs:
            r = s["variants"].get(v) if s else None
            if not r: rows.append([SHORT[t], LAB.get(v, v), "未运行"] + ["—"] * 10); continue
            hk = HOLM.get(f"{t}/{DEC_KEY.get(v, '')}", {})
            rows.append([SHORT[t], LAB.get(v, v), f2(r["acc_item"]), f"{d2(r['delta_vs_B'])} {ci(r['ci95'])}" + (f"（基线 {r['base']}）" if r["base"] != "B" else ""), pv(r["p_signflip"]), pv(hk.get("p_holm")) if hk else "—", f"{d2(r['delta_debiased'])} {ci(r['ci95_debiased'])}", f"{d2(r['delta_sw_r0'])} {ci(r['ci95_sw_r0'])}", f"{d2(r['delta_sw_stable'])}",
                         f"{r['wrong_to_right']} / {r['right_to_wrong']} / {r['changed_rows']}", " / ".join(f"{r['by_task'][k] - s['variants'].get('B_eager', {'by_task': {k: s['B']['acc_item']}})['by_task'].get(k, 0):+.1f}" if False else f"{r['by_task'][k]:.1f}" for k in ["sound", "music", "speech"]), str(r.get("letter_marginal_K4")), (f"{(r.get('cost') or {}).get('forwards','—')} 前向，{(r.get('cost') or {}).get('ms_per_row') and f2((r.get('cost') or {}).get('ms_per_row')) or '—'} ms" )])
    return rows
HD = ["模型", "变体", "逐题准确率", "Δ vs B [95% CI]", "簇符号翻转 p", "Holm p（主变体）", "去偏后 Δ [CI]", "静音答错子集 Δ [CI]", "全旋转静音错 Δ", "修对 / 改错 / 改答行", "sound / music / speech", "预测字母边际 (A–D)", "成本"]
both("<h3>2.1 MATA（arXiv 2509.18816）</h3><p class='note'>论文：Qwen2-Audio 59.4→64.8（+5.4），Qwen2.5-Omni-7B 71.1→73.6（+2.5），α 在 test-mini 上选，评测协议未说明。我们：pre-softmax 分数 ×(1+α)，仅最后 token、音频段 key、全部头；中间层按 28 层的 10–20 比例映射；静音输入对照检验增益是否需要音频。</p>" + table(HD, var_rows(["B_eager", "mata_main", "mata_a005", "mata_a02", "mata_lit", "mata_sil"])), "\n### MATA\n" + md_table(HD[:9], [r[:9] for r in var_rows(["mata_main", "mata_sil"])]))
both("<h3>2.2 AAD（arXiv 2506.07233）</h3><p class='note'>论文：有/无音频对比解码，空白音频 = 全零波形，α∈{0.5, 1.0}；未在 MMAU 上评测；TCD 论文报告其在 Qwen2.5-Omni 的 MMAU 上略降。我们：对字母 log-softmax 做 (1+α)z_B − αz_{B_S}，离线。</p>" + table(HD, var_rows(["aad_a05", "aad_a10"])), "\n### AAD\n" + md_table(HD[:9], [r[:9] for r in var_rows(["aad_a05", "aad_a10"])]))
rows = []
for t in TAGS:
    s = SC[t]; r = s["variants"].get("tcd_main") if s else None
    if r: rows.append([SHORT[t], f2(r.get("gate_mean")), f"{100*r.get('gate_zero_frac', 0):.1f}", f2(r.get("lambda_mean")), f"{100*r.get('omega_letter_frac', 0):.1f}", f2(r.get("r_last4_mean")), f2(r.get("H_mean"))])
both("<h3>2.3 TCD（arXiv 2604.15383）</h3><p class='note'>论文：Qwen2-Audio 62.3→63.8，Qwen2.5-Omni 71.5→73.2；高斯噪声负样本反而降到 59.9。我们：Hann 窗 W∈[8,30] ms 由编码器稳定度 S 决定、RMS 保持、重新编码；d⁺=relu(z−z̃) 只作用于 Top16(z)∪Top8(z̃) 内的字母；门控 g=min(2·r·H^0.5, 1)；λ∈[0.3,1.5] 由 S 决定。注意：RMS 保持会把稳态音调原样放回、把瞬态抹平。W=8–30 ms 的 Hann 窗相当于 ~70–250 Hz 的低通，“仅慢路径作答”这一行显示慢路径保留了多少可用信息——若它接近 B_S（静音），TCD 在此就等价于一个带门控的 AAD。</p>" + table(HD, var_rows(["tcd_main", "tcd_W8", "tcd_W30", "tcd_nogate", "tcd_signed", "blur_only"])) + table(["模型", "门控均值", "门控为 0 的行 %", "λ 均值", "字母落在候选集 Ω 的比例 %", "末 4 层音频注意力比 r 均值", "top-5 归一化熵均值"], rows), "\n### TCD\n" + md_table(HD[:9], [r[:9] for r in var_rows(["tcd_main", "blur_only"])]))
rows = []
for t in TAGS:
    for p_ in ["075", "050"]:
        c = J(f"vti_calib_{t}_p{p_}")
        if c: rows.append([SHORT[t], c["ratio"], c["n"], c["m"], f"{np.mean([e['explained'] for e in c['enc']]):.2f}（{min(e['explained'] for e in c['enc']):.2f}–{max(e['explained'] for e in c['enc']):.2f}）", f"{np.mean([e['mean_shift_norm'] for e in c['enc']]):.2f}", f"{c['proj']['explained']:.2f} / {c['proj']['mean_shift_norm']:.2f}"])
both("<h3>2.4 VTI-audio（arXiv 2410.15778 视觉侧的音频改编）</h3><p class='note'>论文（视觉）：随机遮蔽副本平均 − 原图 的逐层逐位置位移，50 张图做 PCA 第一主方向，α 网格 0.1–1.0，LLaVA POPE 79.8→86.5。我们：波形上零化 100 ms 片段（遮蔽率 0.75 / 0.5），每层取时间均值位移，50 段音频 PCA 第一主方向（方向按平均位移范数缩放，α=1 即加一个平均位移），加到编码器每层所有位置；另一变体加到投影层输出。校准音频在 1000 题内（无标签），另报排除校准题的数字。</p>" + table(HD, var_rows(["vti_enc_a05_p075", "vti_enc_a02_p075", "vti_enc_a01_p075", "vti_enc_a10_p075", "vti_enc_a05_p050", "vti_proj_a05_p075", "vti_proj_a02_p075"])) + table(["模型", "遮蔽率", "校准段数", "副本数", "编码器各层 PC1 解释方差（均值，范围）", "平均位移范数（层均）", "投影层 PC1 解释方差 / 位移范数"], rows), "\n### VTI-audio\n" + md_table(HD[:9], [r[:9] for r in var_rows(["vti_enc_a05_p075", "vti_proj_a05_p075"])]))
rows = []
for t in TAGS:
    s = SC[t]
    if not s: continue
    for v in ["crop_XC_rel", "crop_C_rel", "crop_C_rand"]:
        r = s["variants"].get(v)
        if r: rows.append([SHORT[t], LAB[v], r.get("n_items_whole_clip"), d2(r.get("delta_cropped_items_only"))])
both("<h3>2.5 注意力引导的时间裁剪（arXiv 2502.17422 的时间域改编）</h3><p class='note'>显著度 = B 的末 token 对各音频 token 的注意力（TFO-01 窗口层、各头均值）除以通用提示（“Describe the audio.”）下的同一量，1 s 平滑；窗长 max(3 s, 0.3×时长)，以峰值为中心。对照：同长随机窗。</p>" + table(HD, var_rows(["crop_XC_rel", "crop_C_rel", "crop_C_rand"])) + table(["模型", "变体", "窗 = 整段的题数", "仅在被裁剪的题上的 Δ"], rows), "\n### 裁剪\n" + md_table(HD[:9], [r[:9] for r in var_rows(["crop_XC_rel", "crop_C_rand"])]))
rows = []; rows_e = []
for t in TAGS:
    s = SC[t]; r = s["variants"].get("sink_neutralize") if s else None
    if r: rows.append([SHORT[t], f"{r.get('rows_with_outliers_pct', 0):.1f}", f2(r.get("mean_outlier_tokens")), f2(r.get("mean_audio_tokens")), f2(r.get("llm_input_max_over_median_mean"))])
    d = s.get("enc_sink_diag") if s else None
    if d:
        em = d["emergence_layer"]; rows_e.append([SHORT[t], f"{d['enc_layers']}", (f"第 {em + 1} 层" if em is not None else "无"), f2(d["last_layer_max_over_median_mean"]), f"{d['last_layer_rows_with_outliers_pct']:.1f}", f2(d["last_layer_mean_n_out5"]), f"{d['T_median']:.0f}", ", ".join(f"{p}（{c}）" for p, c in d["argmax_mod100_top"][:4]), " / ".join(f"{x:.2f}" for x in d["argmax_rel_pct_10_50_90"])])
    for v in ["sink_enc_last", "sink_enc_all"]:
        r = s["variants"].get(v) if s else None
        if r: rows.append([SHORT[t] + "·" + ("末层" if v.endswith("last") else "逐层"), f"{r.get('rows_with_outliers_pct', 0):.1f}", f2(r.get("mean_outlier_frames_last_layer")) + f"（全层累计 {f2(r.get('mean_outlier_frames_total'))}，命中 {f2(r.get('mean_layers_hit'))} 层）", f2(r.get("mean_frames")), "—"])
both("<h3>2.6 编码器 sink 诊断与中和（arXiv 2506.08010 的诊断改编）</h3><p class='note'>预注册位点是 LLM 输入（投影后的音频嵌入）。诊断表明巨量激活帧出现在编码器后段，但编码器末尾的 LayerNorm（Omni：池化 → ln_post → 投影；Qwen2-Audio / Voxtral：layer_norm → 投影）把范数归一化了，所以 LLM 输入处按范数找不到它们，预注册变体在无离群 token 的模型上恰好等于 B。事后补充（非预注册、Omni 结果出来后加的）：在编码器内部中和——末层输出一次（编码器内部仍保留 sink 供注意力“停靠”，只是 LLM 看不到它们）或每层输出都做；离群帧用相邻非离群帧的均值替换。</p>"
     + table(["模型", "编码器层数", "巨量激活出现层（>50% 题）", "末层 最大/中位数 范数比（题均）", "末层含离群帧的题 %", "末层离群帧数（题均）", "帧数中位数", "末层最大范数帧位置 mod 100（题数）", "相对位置 10/50/90 分位"], rows_e, "来自 B_eager 捕获的逐层范数统计（r=0 行）。Omni 编码器按 100 帧分块注意力，位置 mod 100 集中说明每块一个 sink。")
     + table(HD, var_rows(["sink_neutralize", "sink_enc_last", "sink_enc_all"])) + table(["模型 / 位点", "含离群帧（token）的行 %", "每行离群数（均值）", "每行帧（token）数", "LLM 输入 最大/中位数 范数比"], rows, "判据：范数 > 行内中位数 × 5。"), "\n### sink\n" + md_table(HD[:9], [r[:9] for r in var_rows(["sink_neutralize", "sink_enc_last", "sink_enc_all"])]))
both(img("f5_enc_sink.png"), "![enc sink](figs/f5_enc_sink.png)")
rows = []
for t in TAGS:
    s = SC[t]
    if s and "prompt_pool_oracle_item" in s: rows.append([SHORT[t], f2(s["prompt_pool_oracle_item"]), f2(s["variants"].get("prompt_vote5", {}).get("acc_item")), d2(s.get("bars_TFO04", {}).get("perm3_B", {}).get("delta_vs_B")), d2(s.get("bars_TFO04", {}).get("pool_vote", {}).get("delta_vs_B"))])
both("<h3>2.7 提示程序投票（DCASE 2026 Task 5 报告的字母打分改编）</h3>" + table(HD, var_rows(["prompt_vote5", "prompt_mean5", "prompt_elim", "prompt_acoustic", "prompt_counterfactual", "prompt_P3"])) + table(["模型", "5 程序 oracle（覆盖）", "5 程序投票", "三排列 B 聚合 Δ（3 前向）", "TFO-03 8 路径池投票 Δ"], rows), "\n### 提示程序投票\n" + md_table(HD[:9], [r[:9] for r in var_rows(["prompt_vote5"])]))
both(img("f2_debias.png") + img("f3_subset.png") + img("f4_cost.png"), "![debias](figs/f2_debias.png)\n\n![subset](figs/f3_subset.png)\n\n![cost](figs/f4_cost.png)")
sec("3. 判定")
rows = []
for t in TAGS:
    s = SC[t]
    if not s: continue
    for fam, v, ctrl in MAINS:
        d = s["decision"].get(DEC_KEY[v])
        if not d: rows.append([SHORT[t], fam, "未运行"] + ["—"] * 6); continue
        rows.append([SHORT[t], fam, yn(d["beats_B"]), yn(d["beats_B_debiased"]), yn(d["positive_on_silence_wrong"]), yn(d["not_dominated_by_perm3"]), (f"{d2(d.get('silence_control_delta'))}（{'同等增益' if d.get('silence_control_shows_same_gain') else '无'}）" if "silence_control_delta" in d else "—"), f"<b>{yn(d['replicated_under_control'])}</b>"])
hd = ["模型", "方法", "优于 B（CI>0）", "去偏后仍优于 B", "静音答错子集为正", "不被三排列聚合压过", "静音输入对照 Δ", "受控复现"]
both(table(hd, rows, CFG["decision"]) + f"<p><b>结论。</b>{verdict}</p><p>交付：<code>config.json</code>、<code>protocol.md</code>（预注册 {prereg}）、<code>results/score_&lt;tag&gt;.json</code>、<code>holm.json</code>、<code>manifest.json</code>、<code>prep_&lt;tag&gt;.json</code>、<code>vti_calib_*.json</code>、<code>cache/var_*.npz</code>（不入库）；复现 <code>./run_chain.sh</code> 后 <code>score.py; report_figs.py; report.py</code>。</p>",
     md_table(hd, [[c.replace("<b>", "**").replace("</b>", "**") for c in r] for r in rows]) + f"\n**结论。** {verdict}\n")
CSS = """body{font-family:'Noto Sans CJK SC','PingFang SC','Microsoft YaHei',sans-serif;max-width:1500px;margin:20px auto;padding:0 20px;color:#222;line-height:1.5}
table{border-collapse:collapse;font-size:12.5px;margin:8px 0 14px 0}th,td{border:1px solid #ddd;padding:4px 7px;text-align:left;vertical-align:top}th{background:#f4f6f8}
.note{color:#555;font-size:12.5px}.missing{color:#b00;font-weight:bold}.box{background:#f7f9fc;border:1px solid #dde3ea;border-radius:8px;padding:12px 18px}h2{border-bottom:2px solid #257de0;padding-bottom:4px;margin-top:34px}details{margin:8px 0}summary{cursor:pointer;color:#257de0}"""
html = f"<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'><title>TFO-05 Controlled replication of training-free LALM interventions</title><style>{CSS}</style></head><body><h1>TFO-05｜文献免训练干预的受控复现</h1><p class='note'>MATA / AAD / TCD / VTI-audio / 注意力裁剪 / sink 中和 / 提示程序投票；MMAU test-mini 全部排列 3,974 行 / 模型；首 token 字母 logits；逐题等权。</p>" + "\n".join(H) + "</body></html>"
open(os.path.join(ROOT, "REPORT.html"), "w").write(html); open(os.path.join(ROOT, "SUMMARY.md"), "w").write("# TFO-05｜文献免训练干预的受控复现 — 摘要\n\n" + "\n".join(m for m in MD if m))
dm = ["# TFO-05 DECISION\n", f"日期 {now}；代码 {ver}（预注册 {prereg}）。\n", f"## 判定\n{verdict}\n"]
for t in TAGS:
    s = SC[t]
    if not s: continue
    dm.append(f"\n### {NAMES[t]}（B {f2(s['B']['acc_item'])}，三排列 B 聚合 {d2(s.get('bars_TFO04', {}).get('perm3_B', {}).get('delta_vs_B'))}）")
    for fam, v, ctrl in MAINS:
        r = s["variants"].get(v); d = s["decision"].get(DEC_KEY[v]) or {}
        if not r: dm.append(f"- {fam}：未运行"); continue
        dm.append(f"- {fam}（{LAB[v]}）：Δ {d2(r['delta_vs_B'])} {ci(r['ci95'])}，去偏后 {d2(r['delta_debiased'])}，静音答错子集 {d2(r['delta_sw_r0'])}" + (f"，静音对照 {d2(d.get('silence_control_delta'))}" if "silence_control_delta" in d else "") + f" → 受控复现 {yn(d.get('replicated_under_control'))}")
open(os.path.join(ROOT, "DECISION.md"), "w").write("\n".join(dm))
print("REPORT.html", len(html) // 1024, "KB;", verdict)
