# TFO-01 — 模型答错时，能否从中间层找回有用的声学证据？

独立于上一轮代码（`..`）的目录；旧代码、缓存、结果均未改动。预注册配置见 `config.json`，预注册提交 `results/CODE_VERSION_PREREG.txt`。

## 流程
```
./run_all.sh                       # 全流程
../.venv/bin/python -m pytest -q tests
```
| 步骤 | 脚本 | 产物 |
|---|---|---|
| 题目表（id、音频 md5、选项文本） | make_items.py | results/items.json |
| 旧缓存读出核验（末层 lens vs 原生、P0 基线、旧旋转） | verify_readout.py | results/readout_check.json |
| 正式缓存：全部循环排列 × {audio, silence, mismatch} | cache_perm.py / run_cache_chain.sh | cache/perm_<tag>.pt, logs/ |
| 正式缓存对齐检查 + 配对表 | verify_formal.py | results/formal_check_<tag>.json, results/pairing_<tag>.json |
| 无标签预测（主方法 + 对照，含触发原因、候选内容、层轨迹） | predict.py | results/pred_<set>.jsonl |
| 评分（Acc、Δpp、触发、错→对/对→错/错→错、簇 bootstrap、McNemar、一致性、等触发数对照、上一轮对比） | score.py | results/score_<set>.json |
| 诊断（覆盖、gold 支持、假支持、真实/静音/错配、置换检验、跨排列、案例） | diagnose.py | results/diag_<set>.json |
| 图 / 报告 | report_figs.py, report.py | figs/*.png, REPORT.html, SUMMARY.md |

集合命名：`scr_<tag>`（初筛，原顺序旧缓存）、`scr_<tag>_rot`（初筛，旧旋转）、`fml_<tag>`（正式，全部循环排列）。tag ∈ {q2a_instruct, omni3b, voxtral}。

## 规则（预注册，tfo/rule.py）
窗口 W = 1 起算的 block ⌈0.5L⌉…⌊0.9L⌋。a = 末层（原生字母 logits）第一名，b = 第二名。若 b 在 W 中严格超过一半的层排第一、且其中至少连续 3 层排第一，则答 b，否则答 a。
