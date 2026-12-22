# TFO-03 — Knowing What to Listen For

提前知道问题，再听一次，能否提取更有用的声学证据？独立目录；复用 TFO-01 的题目表、配对表与正式缓存（真实 / 静音 / 错配 logits，全部循环排列），旧实验与论文原稿未改动。预注册配置 `config.json`，预注册提交 `results/CODE_VERSION_PREREG.txt`。

## 流程
```
./run_all.sh                       # 全流程（GPU 部分 ./run_chain.sh，三模型约 4–5 h）
../.venv/bin/python -m pytest -q tests
```
| 步骤 | 脚本 | 产物 |
|---|---|---|
| 协议与缓存审计（行对齐、三种口径原生准确率、去偏数字来源、首 token 字母率、成本） | audit.py | results/audit.json |
| P0：同错组内正确候选的相对得分（ΔS、ΔM、分组、对照、去偏、跨排列） | p0_support.py | results/p0_<tag>.json, p0_rows_<tag>.npz |
| 无标签小批次检查（模板、token 顺序、占位符展开、位置编码、mask、截断、字母率、成本；B/B_S 对 TFO-01） | smoke.py | results/smoke_<tag>.json |
| 全量条件运行（14 条件 × 3,974 行；按条件断点续跑） | run_conditions.py / run_chain.sh | cache/cond_<tag>_<cond>.npz, results/manifest.json |
| 预测落盘（评分前） | export_preds.py | results/pred_<tag>.jsonl |
| 评分（三种口径、簇 bootstrap、簇符号翻转检验 + Holm、修对/改错、真实 vs 静音、计数题、P0 分组追踪、去偏敏感性、判定、案例） | score.py | results/score_<tag>.json |
| 机制线索（固定抽样：相同音频在不同前缀下的 decoder 表示；音频塔输出一致性） | mech_probe.py | results/mech_<tag>.json |
| 图 / 报告 | report_figs.py, report.py | figs/*.png, REPORT.html, SUMMARY.md |

tag ∈ {omni3b, q2a_instruct, voxtral}（预注册运行顺序）。条件：B=X Q O, F=Q X O, FQ=Q X Q O, RQ=X Q Q O, FN=N X Q O, B_S/FQ_S/RQ_S（静音版），L=X Q X Q O, RR=X X Q Q O, LN=X N X Q O, LS=X Q S Q O, LM=X Q M Q O, XNSQO=X N S Q O。

## 断点与恢复
- `run_conditions.py --tag <tag>` 跳过已完成条件（cache/cond_*.npz），从 `cache/partial_*.npz` 续跑（每 500 行一个检查点）。
- 单模型重跑：`TAGS=<tag> ./run_chain.sh`；只跑部分条件：`run_conditions.py --tag <tag> --conds B,FQ,RQ,L,RR`。
- 评分与报告可在任何时候对已完成条件运行：`export_preds.py <tag>; score.py <tag>; report_figs.py; report.py`，未运行条件在报告中标注。
