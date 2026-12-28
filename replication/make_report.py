import base64, os
def img(path, cap):
    b = base64.b64encode(open(path, "rb").read()).decode()
    return f'<figure><img src="data:image/png;base64,{b}" alt="{cap}"><figcaption>{cap}</figcaption></figure>'
def table(head, rows):
    h = "".join(f"<th>{c}</th>" for c in head); b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"
css = """
:root{--ink:#1f2328;--muted:#59636e;--line:#d8dee4;--bg:#fff;--soft:#f6f8fa;--acc:#0b5fff;--warn:#b35c00;--ok:#1a7f37}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei",Helvetica,Arial,sans-serif}
main{max-width:980px;margin:0 auto;padding:40px 28px 80px}h1{font-size:30px;line-height:1.25;margin:0 0 6px}h2{font-size:22px;margin:44px 0 12px;padding-top:12px;border-top:1px solid var(--line)}h3{font-size:17px;margin:26px 0 8px}
.sub{color:var(--muted);margin:0 0 22px}.kicker{display:inline-block;font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--acc);font-weight:600;margin-bottom:8px}
.box{background:var(--soft);border:1px solid var(--line);border-radius:10px;padding:16px 20px;margin:18px 0}.box.key{border-left:4px solid var(--acc)}.box.warn{border-left:4px solid var(--warn)}
table{border-collapse:collapse;width:100%;margin:14px 0 20px;font-size:14px}th,td{border-bottom:1px solid var(--line);padding:7px 9px;text-align:left;vertical-align:top}th{background:var(--soft);font-weight:600}tbody tr:nth-child(even){background:#fafbfc}
td:first-child,th:first-child{white-space:nowrap}figure{margin:22px 0}figure img{width:100%;height:auto;border:1px solid var(--line);border-radius:8px}figcaption{font-size:13px;color:var(--muted);margin-top:6px}
ol,ul{padding-left:22px}li{margin:4px 0}code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px;background:var(--soft);padding:1px 5px;border-radius:4px}
.toc{columns:2;column-gap:28px;font-size:14px}.toc a{color:var(--acc);text-decoration:none}.toc a:hover{text-decoration:underline}.g{color:var(--ok);font-weight:600}.r{color:var(--warn);font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:14px 0}.stat{background:var(--soft);border:1px solid var(--line);border-radius:10px;padding:12px 14px}.stat b{display:block;font-size:24px;line-height:1.2}.stat span{font-size:13px;color:var(--muted)}
@media print{main{max-width:none;padding:0}h2{page-break-after:avoid}figure{page-break-inside:avoid}}
"""
H = []
H.append(f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>音频–静音 Steering：从复现到否定</title><style>{css}</style></head><body><main>
<div class="kicker">项目总结 · 2026-12-18 至 2026-12-21</div>
<h1>音频–静音 Steering：从复现到否定</h1>
<p class="sub">arXiv 2603.06854 在五个大型音频语言模型上的复现、信息审计、位置先验控制实验，以及三个后续干预方案的结果。数据集 MMAU test-mini（1000 题）。</p>
<div class="box key"><b>一句话结论。</b>论文的专家头定位是真的；它带来的准确率增益不是。增益在良好提示下是 MMAU 选项位置先验的修正，在弱提示下是通用的对比解码效应，两种情况下都与专家头无关，而且都能被更便宜的方法替代。在此之后尝试的三个干预方案（注意力放大、音频段内 steering、生成阶段对比解码）全部为零。</div>
<div class="grid">
<div class="stat"><b>5</b><span>复现模型：Qwen2-Audio、R1-AQA、Omni-7B/3B、Voxtral</span></div>
<div class="stat"><b>+1.9 → 0</b><span>Qwen2-Audio 上论文方法的增益，字母校准或选项旋转后</span></div>
<div class="stat"><b>395 / 201 / 79</b><span>金标答 A 次数 / 模型有音频答 A / 静音时答 A</span></div>
<div class="stat"><b>0.80–0.87</b><span>最终位置残差上“是否答对”探针的 AUC（注意力信号 0.56–0.65）</span></div>
</div>
<h2 id="toc">目录</h2><div class="toc"><ol>
<li><a href="#s1">起点与五模型复现</a></li><li><a href="#s2">信息审计：模型里有什么，差值里是什么</a></li><li><a href="#s3">增益从哪里来：校准、旋转与提示状态</a></li>
<li><a href="#s4">为什么以前的 steering 看起来有效</a></li><li><a href="#s5">三个后续方案 A / B / C</a></li><li><a href="#s6">总体结论、建议与文件</a></li></ol></div>
""")
H.append("""<h2 id="s1">1. 起点与五模型复现</h2>
<p><b>论文方法。</b>以最终提示位置对音频 token 的注意力份额与正确性的相关选出 K=20 个专家头，诱导出层集合 L 和权重 w<sub>ℓ</sub>=n<sub>ℓ</sub>/K；对每题做两次前向（真实音频 / 等长全零静音），取各层最终位置残差差值的加权和 s(x)，以 h* = h<sub>final</sub> + β·s(x) 送入 LM head。报告 Qwen2-Audio 49.20→57.25（+8.05）、R1-AQA 64.50→69.40（+4.90）。</p>
<p><b>我们的设置。</b>字母 logit 打分；四个条件缓存（音频 / 静音 / 白噪声 / 时间反转）；所有超参数（α、β、层、头集合）5 折交叉验证；McNemar 检验；20 组随机头对照。</p>""")
H.append(table(["模型","基线","仅静音","论文方法 K=20（CV）","随机头","listening AUC（随机）"],[
["Qwen2-Audio-7B-Instruct","62.9","35.8","64.8（+1.9，p=0.03）","64.5 ± 0.5","0.73（0.55）"],
["R1-AQA","65.7","39.3","65.4（−0.3）","65.3 ± 0.2","0.76（0.59）"],
["Qwen2.5-Omni-7B","74.7","54.6","73.9（−0.8）","74.1 ± 0.3","0.67（0.58）"],
["Qwen2.5-Omni-3B","73.6","52.2","75.1（+1.5，p=0.10）","74.1 ± 0.5","0.78（0.59）"],
["Voxtral-Mini-3B","63.7","47.7","63.6（−0.1）","63.4 ± 0.3","0.69（0.62）"]]))
H.append("""<ul><li><span class="g">定位复现：</span>专家头的 listening score 在每个模型上高于随机头；Qwen2-Audio 诱导出的层集合 {15–24, 26, 27} 与论文的 {14, 18–24, 26} 基本一致。</li>
<li><span class="r">增益不复现：</span>只有 Qwen2-Audio 系有 +2 左右，且随机头给出同样的量；任何（层，β）组合的 oracle 不超过基线 +1.5；logit 层面的对比解码从不显著。</li>
<li>残差范数从第 1 层到末层增长约 100 倍，论文聚合的中间层差值加到末层在数值上可忽略；范数匹配后结论不变。</li></ul>""")
H.append("""<h2 id="s2">2. 信息审计：模型里有什么，差值里是什么</h2>
<p>方法：在缓存的各层最终位置残差、以及新提取的音频 token 池化表示上做嵌套交叉验证的 ridge 探针；对 audio−silence 差值做方差分解；统计错误类型。</p>
<h3>2.1 “存在但未被读出”的音频信息：没有</h3>""")
H.append(table(["模型","模型","最终位置表示探针（最优层）","8 参数字母 logit 校准","McNemar 探针 vs 校准","静音表示探针","正确性探针 AUC / 注意力 AUC"],[
["Qwen2-Audio-7B-Instruct","62.9","69.9","69.8","p=1.00","52.0","0.84 / 0.57"],["R1-AQA","65.7","68.5","69.1","p=0.65","49.7","0.83 / 0.56"],
["Qwen2.5-Omni-7B","74.7","75.7","76.2","p=0.62","59.3","0.87 / 0.59"],["Qwen2.5-Omni-3B","73.6","74.6","74.8","p=0.89","56.5","0.85 / 0.59"],["Voxtral-Mini-3B","63.7","66.2","63.8","p=0.03","52.9","0.80 / 0.65"]]))
H.append("""<p>表示探针高出模型 +1 到 +7，但只用模型自己 8 个字母 logit 做校准就拿到同样的量。Qwen2-Audio 上探针修对的 147 题里 115 题纯文本（静音）探针也能修对，只有 23 题需要音频差值。</p>
<h3>2.2 差值的成分</h3>""")
H.append(table(["模型","层","数据源身份","任务领域","log 时长","正确字母","预测字母的变化"],[
["Qwen2-Audio","9/32","46%","24%","5.5%","1.9%","5.3%"],["Qwen2-Audio","25/32","9%","4%","0.9%","4.4%","13.0%"],
["Omni-7B","8/28","34%","15%","7.6%","0.9%","3.5%"],["Omni-7B","22/28","9%","3%","0.9%","5.5%","15.3%"],
["Voxtral","8/30","33%","14%","6.1%","0.8%","4.0%"],["Voxtral","23/30","17%","9%","2.2%","5.5%","17.3%"]]))
H.append(img("results/figs/f4_delta_variance.png","图 1. audio−silence 差值各层方差中被数据源身份、领域、时长、正确字母、决策变化解释的比例。论文聚合的中间层里主要是录音来源和“有无信号”的通用位移。"))
H.append("""<h3>2.3 音频 token 流与错误类型</h3>
<ul><li>从音频 token 的池化表示可解码任务领域 93–97%、数据源 81–85%（多数类 21.5%）。不依赖问题的选项内容探针 36–41%，几乎不高于纯文本先验 36.1%；说话人角色、声音事件、情感基调类高出文本先验 21–41 点，逐说话人情感、重音计数、速度、音乐时序类为零或负。</li>
<li>102 题五模型全错，417 题全对。错误以“音频没有改变静音时的错答”为主（每模型 147–266），“听错”58–81，“音频有害”31–61。</li>
<li>最难子类：音乐时序推理 36% 全错、情感翻转 30%、说话人计数 28%、逐说话人情感 25%。它们既没有读出缺口，池化 token 里也探不到内容，是编码或池化层面的下限。</li>
<li>唯一稳定的正结果：最终位置残差上的正确性探针 AUC 0.80–0.87。</li></ul>""")
H.append("""<h2 id="s3">3. 增益从哪里来：校准、旋转与提示状态</h2>
<h3>3.1 字母先验与校准</h3>""")
H.append(table(["模型","基线","有音频答 A / 静音答 A（金标 395）","校准后基线","末层 β=2 steering：准确率 / 答 A","校准后再 steering（β=0.5 / 1 / 2）"],[
["Qwen2-Audio-7B-Instruct","62.9","201 / 79","69.8（+6.9）","64.8 / 241","70.2 / 69.5 / 68.7"],["R1-AQA","65.7","260 / 150","69.1（+3.4）","66.6 / 283","69.4 / 68.2 / 67.0"],
["Qwen2.5-Omni-7B","74.7","327 / 287","76.2（+1.5）","75.0 / 326","76.6 / 76.1 / 74.2"],["Qwen2.5-Omni-3B","73.6","386 / 367","74.8（+1.2）","74.8 / 367","74.3 / 73.7 / 72.5"],["Voxtral-Mini-3B","63.7","401 / 434","63.8（+0.1）","63.6 / 376","64.6 / 64.3 / 62.7"]]))
H.append(img("results/figs/f1_steer_raw_vs_calibrated.png","图 2. 五个模型上末层 steering 与论文方法在不同 β 下的原始准确率（实线）与字母校准后准确率（虚线）。校准后没有任何 β 超过校准基线。"))
H.append(img("results/figs/f2_letter_histograms.png","图 3. Qwen2-Audio 预测字母直方图：金标 / 有音频 / 静音 / steering 后。左为原始顺序，右为选项旋转后。静音把模型推向 C/D，steering 把它推回 A。"))
H.append("<h3>3.2 选项旋转：金标均匀后增益归零</h3>")
H.append(table(["模型","基线 原始 → 旋转","论文方法 CV 增益 原始 → 旋转（p）","旋转后随机头","旋转后校准 Δ"],[
["Qwen2-Audio-7B-Instruct","62.9 → 66.1","+1.9 → +0.5（0.59）","+0.0 ± 0.3","+0.3"],["R1-AQA","65.7 → 67.9","−0.3 → +0.0（1.00）","−0.2 ± 0.2","+0.3"],
["Qwen2.5-Omni-7B","74.7 → 74.3","−0.8 → +0.2（0.89）","+0.1 ± 0.4","+0.9"],["Qwen2.5-Omni-3B","73.6 → 73.5","+1.5 → −0.3（0.78）","+0.4 ± 0.5","+0.3"],["Voxtral-Mini-3B","63.7 → 59.6","−0.1 → +0.4（0.72）","+0.6 ± 0.4","+0.1"]]))
H.append(img("results/figs/f3_rotation_control.png","图 4. 选项旋转前后的基线（左）与论文方法增益（右）。基线随旋转移动最多 4 点，增益全部归零。"))
H.append("<h3>3.3 提示状态决定对照在做什么（Qwen2-Audio，原始顺序）</h3>")
H.append(table(["提示","首 token 是字母","基线","论文方法 CV","随机头","logit 对比解码","校准后仍剩"],[
["P0 我们的（有字母指令）","1.00","62.9","+1.9","+1.6","+1.5","+0.1"],["P3 “只回复字母”","1.00","60.5","+3.0","+3.0","+3.3","+1.1"],
["P2 “Options … Answer:”","0.43","65.0","+1.5","+1.1","+1.2","+2.3"],["P1 MMAU 原生格式、无指令","0.02","60.3","+4.9","+3.7","+3.3","+4.4"],["R1-AQA，P1","0.00","67.1","+1.2","+0.9","+0.9","+1.5"]]))
H.append(img("results/figs/f5_deficit_vs_gain.png","图 5. 14 个（模型 × 提示 × 顺序）设置下，论文方法增益与“字母校准本身能带来多少”的关系。P1 是例外：弱提示下的通用对比解码效应。"))
H.append("""<div class="box warn"><b>论文做了什么、没做什么。</b>做了：随机头对照、单独划分选超参、McNemar。没做：字母分布与金标对比、选项置换、内容无关的对照（字母偏置、logit 对比解码）、对 49.2 基线的解释（该数字等于 MMAU 原论文用自由生成得到的成绩，暗示其提示下模型不输出字母）。论文自己的随机头已有 +2 到 +3，专家头多出的 +5 我们在任何设置下都未复现。</div>""")
H.append("""<h2 id="s4">4. 为什么以前的 steering 看起来有效</h2>
<p>方向要说准：模型不是偏向 A，而是<b>对 A 有负偏置</b>；金标才偏向 A。两者方向相反，steering 恰好把模型往金标那边推了一点。</p>
<ol><li><b>金标偏向 A。</b>A/B/C/D = 395/271/208/126。</li>
<li><b>Qwen2-Audio 答 A 太少。</b>有音频 201 次 A、373 次 C；静音时 79 次 A、465 次 C。没有内容可依赖时，模型退回一个偏向后面选项的位置先验。</li>
<li><b>差值因此带着“推向 A”的分量。</b>h<sub>aud</sub> + β(h<sub>aud</sub> − h<sub>sil</sub>) = (1+β)h<sub>aud</sub> − βh<sub>sil</sub>，就是逐样本减掉静音状态的字母偏好。</li>
<li><b>推多少涨多少，直到噪声主导。</b>β=2 把答 A 推到 241，+1.9；再大，差值里的数据源身份等噪声开始主导，准确率下降。</li>
<li><b>校准做得更好。</b>oracle 的 A 偏置 +5.6，8 参数校准 +6.9，校准后再 steering 无增益；选项旋转后增益归零。</li></ol>
<p>旁证：Omni 与 Voxtral 答 A 327–401 次，接近金标，没有可修的偏差，steering 为零；Qwen2-Audio 上 steering 增益最大的子类（情感状态总结 +13.6、节奏速度 +13.0）正是校准增益最大的子类（+9、+5.6）；P3 提示下偏差更大，增益更大。例外是无指令的 P1：此时模型不打算输出字母，+4.4 校准后仍在，那是通用的对比解码效应，随机头和单标量 logit 对比解码都能拿到大部分，加上指令即消失。</p>""")
H.append("""<h2 id="s5">5. 三个后续方案 A / B / C</h2>
<p>设置：Qwen2-Audio-7B-Instruct，选项旋转后的 MMAU（基线 66.1，校准后 67.7），强度按 5 折 CV 选择，McNemar，字母校准与正确性探针门控作为控制。</p>""")
H.append(table(["方案","做法","最好的变体","Δ vs 基线","p","校准后 Δ","备注"],[
["A 注意力放大","对所选头在音频段上的注意力 logit 加偏置 b∈{0.5…3}，问题位置之后全部 query 生效","专家头 K=20（按折选）","−0.3","0.61","+0.1","随机头 0 到 +0.3；专家层全部头 −0.5；全部头 b=3 崩到 46%；20 头集合只改变约 15 个预测"],
["B 音频段内 steering","第 ℓ 层音频 token h<sub>t</sub> ← h<sub>t</sub> + β(h<sub>t</sub> − ref<sub>t</sub>) 后继续前向；ref 为领域均值、投影掉数据源方向的领域均值、或同位置静音 token；ℓ∈{8,12,16,20,24}，β∈{0.1…0.8}","静音 token 参照，第 20 层 β=0.8","+0.6","0.26","0.0","早层 β=0.8 掉 1–3 点；其余 −0.4 到 +0.1；门控无助"],
["C1 音频 POPE","612 个 yes/no 存在性问题（正确选项应 yes、干扰选项应 no），对比解码 margin<sub>aud</sub> − α·margin<sub>sil</sub> > τ，(α,τ) 按音频分组 CV","α=0.5","+1.5（相对阈值校准基线 74.2）","0.24","—","原始基线 66.3，干扰项 63% 答 yes；一个阈值即到 74.2；对比解码在此之上 +1.5"],
["C2 自由作答","不给选项，贪心生成 20 token，VCD 式对比解码 α∈{0,0.5,1}，按正确选项文本是否出现打分","α=0.5","−0.7（12.3 → 11.6）","0.28","—","干扰项命中 6% 不变；α>0 时 1.5–1.8% 输出切换成中文"]]))
H.append("""<p>三个干预点（检索、音频流、生成）加门控全部为零，和审计的预测一致：这个模型对 MMAU 能线性拿到的音频信息已经进入决策，推理时在任何位置放大都不产生新的正确答案。限制：只在一个模型上做了，强度网格有限。</p>""")
H.append("""<h2 id="s6">6. 总体结论、建议与文件</h2>
<ol><li>专家头定位可复现；它带来的 steering 增益不可复现，可复现的那部分是字母先验修正（良好提示）或通用对比解码（弱提示），均与专家头无关。</li>
<li>MMAU 上任何 steering 或对比解码的增益，必须对照字母校准或选项旋转后的基线、匹配的随机头、以及不同提示状态来报告。</li>
<li>评测建议：给出明确的作答格式指令，并做选项旋转或字母校准；仅旋转就能让排行榜移动 ±4 点。</li>
<li>这类模型在 MMAU 上能线性拿到的音频信息已被用上；难子类的失败是感知或池化层面的下限，推理时干预碰不到。</li>
<li>仍值得做的：带帧级标签的 token 级审计（难子类信息是否在编码器里）；把正确性探针做成跨数据集可用的选择性回答或算力分配信号；C1 与 A 的门控变体在第二个模型上复核。</li></ol>
<h3>文件</h3>
<ul><li>报告：<code>results/README.md</code>（总览）、<code>AUDIT.md</code>（审计）、<code>ANALYSIS.md</code>（控制实验，六表五图）、<code>DESIGNS.md</code>（三方案）、<code>SUMMARY.md</code>（文字总结）</li>
<li>脚本：<code>cache_multi.py</code>（含 <code>--rotate</code>、<code>--prompt</code>）、<code>cache_tokens.py</code>、<code>analyze.py</code>、<code>audit_readout.py</code> / <code>audit_content.py</code> / <code>audit_delta.py</code>、<code>calib_steer.py</code>、<code>intervene.py</code> / <code>eval_interv.py</code>、<code>cd_open.py</code> / <code>eval_cd.py</code></li>
<li>缓存：<code>cache/*.pt</code>，五个模型 × 原始 / 旋转 / 提示变体的最终位置各层残差、字母 logit、注意力质量；音频 token 池化表示</li></ul>
<p class="sub">所有数字均为留出集结果；子类样本 10–56 个，10 点以内的差异视为噪声；探针基于 800 个训练样本，是可解码信息的下界。</p>
</main></body></html>""")
open("results/report.html", "w").write("\n".join(H)); print("written", os.path.getsize("results/report.html") // 1024, "KB")
