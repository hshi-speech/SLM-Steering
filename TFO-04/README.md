# TFO-04 — Training-Free Acoustic Evidence Verification

纯离线：只读 TFO-03 同次缓存（`../TFO-03/cache/cond_<tag>_<cond>.npz`）与 TFO-01 正式缓存（X/S/M），不做新前向、不生成音频、不加 prompt、不训练或拟合任何 probe / 阈值 / 权重 / 路由器。预注册见 `protocol.md`、`config.json`、`results/CODE_VERSION_PREREG.txt`。

```
./run_all.sh            # 约 10 分钟 CPU
../.venv/bin/python -m pytest -q tests
```
| 步骤 | 脚本 | 产物 |
|---|---|---|
| A 审计（对齐、清单、B/L 修对改错复核、一致率口径、跨轮区分、先验） | audit.py | results/audit.json, cache_manifest.json |
| B 互补性（分歧矩阵、Jaccard、独有修对、oracle 与等路径数对照、随机次序曲线、三种口径、分解、历史对齐） | complement.py | results/complement_<tag>.json |
| C 分歧信号（常规 / 声学 / 负对照 / 对比解码；AUROC、AUPRC、同覆盖曲线、分组、分层匹配 + 簇整体置换；RR/FQ 复核） | signals_analysis.py | results/signals_<tag>.json, signals_rows_<tag>_<P>.npz |
| D 预测（不读答案：主规则、消融、对照、等改答数基线、成本） | predict.py | results/pred_<tag>.jsonl, pred_meta_<tag>.json |
| E 评分（逐题等权 ΔAcc、触发、修对/改错/错换错、损伤率、保留 oracle 比例、簇 bootstrap、符号翻转、12 个主比较 Holm） | score.py | results/score_<tag>.json, holm.json |
| 图 / 报告 / 判定 | report_figs.py, report.py | figs/*.png, REPORT.html, SUMMARY.md, DECISION.md, results/decision.json |

记号：B=X Q O，L=X Q X Q O，RR=X X Q Q O，FQ=Q X Q O；a=argmax B，b=argmax L；d_c=z_c(b)−z_c(a)；G=−d_B；ΔS=d_B−d_{B_S}；u=1[b=g]−1[a=g]。主规则：分歧时仅当 b 在 B 排第二、ΔS>0 且 d_L>G（⇔ d_L+d_B>0，两路径等权平均更支持 b）才改答。
