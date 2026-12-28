# 2. Intermediate-layer letter lens as a correction rule (TFO-01)

Date: 2026-12-21. Models: Qwen2-Audio-7B-Instruct, Qwen2.5-Omni-3B, Voxtral-Mini-3B. Pre-registered
(commit `e82b69e`, see `results/CODE_VERSION_PREREG.txt`); exploratory result; stop rule hit.

## Question

After experiment 1 the steering gain disappeared under option rotation (+1.90 -> +0.50 pp on Qwen2-Audio). When the
model answers wrongly, do the intermediate layers (50-90 % depth) already and persistently support the correct
option, does that support depend on the real audio, and can a frozen, label-free rule read it out at inference?

## Design

* Formal cache: every cyclic rotation of every item (3,974 rows per model) under real audio, silence and mismatched
  audio (`cache_perm.py`); a letter lens (final norm + lm_head letter rows) at every layer (`tfo/lens.py`).
* Rule (`tfo/rule.py`, frozen before results): switch to candidate b when the lens prefers b over the model's answer
  persistently across the pre-registered block of intermediate layers; otherwise keep the answer. Label-free.
* Controls: same rule on silence and on mismatched audio; equal-trigger-count random switching; permutation tests
  of lens stability; screening runs on the original and the old rotated order.
* Scoring: item-level accuracy, cluster bootstrap, McNemar, wrong->right / right->wrong counts, correction rate
  per changed answer.

## Result

| Model (all rotations) | Baseline | Rule | Delta pp [95 % CI] | Trigger % | wrong->right / right->wrong | Corrections per change |
|---|---|---|---|---|---|---|
| Qwen2-Audio-7B-Instruct | 65.16 | 64.12 | -1.04 [-1.68, -0.42] | 5.96 | 55 / 89 | 23.2 % |
| Qwen2.5-Omni-3B | 73.79 | 71.73 | -2.06 [-2.80, -1.34] | 5.79 | 59 / 128 | 25.7 % |
| Voxtral-Mini-3B | 60.05 | 54.36 | -5.68 [-6.80, -4.57] | 20.31 | 180 / 409 | 22.3 % |

* On wrong rows the gold option is first at *some* layer in 41 / 77 / 58 % of rows, but stably first in only
  5.1 / 6.3 / 17.2 %; permutation tests show the stability is above chance (p = 0.001-0.005) yet far too small to
  exploit, and correct rows show the same pattern for wrong candidates.
* Negative on every model and every screening set; the pre-registered stop rule was hit and no variant search followed.

Documents: `SUMMARY.md` (Chinese, all tables), `REPORT.html` (self-contained). Items and pairing tables produced here
(`results/items.json`, `results/pairing_<tag>.json`) and the formal cache are reused by experiments 3-6.

## Files

See the table in the original README below. Package `tfo/`: `data.py` (cache access), `lens.py`, `pairing.py`
(rotation pairing), `rule.py`, `stats.py`. Pipeline: `make_items.py`, `verify_readout.py`, `cache_perm.py`,
`verify_formal.py`, `predict.py`, `score.py`, `diagnose.py`, `report_figs.py`, `report.py`; `tests/`.

## Reproduce

`./run_all.sh` then `../../.venv/bin/python -m pytest -q tests`. GPU for `cache_perm.py`; the rest is CPU.
Paths assume the original layout (`/home/zixiongsu/steering/TFO-01`).

---

## 原始说明（中文）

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
