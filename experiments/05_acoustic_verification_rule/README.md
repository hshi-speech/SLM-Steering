# 5. A frozen acoustic-evidence verification rule, and equal-budget baselines (TFO-04)

Date: 2026-12-22. Models: Qwen2-Audio-7B-Instruct, Qwen2.5-Omni-3B, Voxtral-Mini-3B. Pre-registered
(commit `49b9d13`); final code `cd70b81`; CPU-only, fully offline on the caches of experiments 2 and 4;
exploratory; rule search stopped.

## Question

Experiment 4 showed that the plain prompt `B` and the re-listen prompt `L` disagree on 8-16 % of rows and each fixes
some of the other's errors. Can a frozen, label-free rule use an *acoustic* signal, `DeltaS = d_B - d_{B_S}` (does the
real audio, relative to silence, favour L's candidate?), to pick the right one, and does it beat baselines that cost
the same number of forward passes?

## Design

* **A. Audit** of cache alignment and baselines. **B. Complementarity:** disagreement matrix, oracle(B u L) against
  controls with the same number of paths (two option rotations; random second path).
* **C. Signals** on disagreement rows: AUROC of `DeltaS` for "switching helps" vs conventional signals (rank of the
  candidate in B, margin `G`, `d_L`, consensus), stratified matching, a letter-prior-only signal and the within-letter-pair
  residual of `DeltaS`.
* **D. Rule** (frozen): keep B when B and L agree; on disagreement accept L's candidate only if it is ranked second in
  B, `DeltaS > 0` and `d_L > G`. Ablations: no `DeltaS`, no rank limit, `DeltaS` only. Equal-budget baselines: `avg_BL`,
  `2 z_B - z_{B_S}` (`cd_B`), fixed-pool vote, label-free debias, K-rotation aggregation, `perm3_B`.
* **E. Scoring:** item-level Delta pp, cluster bootstrap, sign-flip, Holm over 12 main comparisons.

## Result

| | Omni-3B (B 73.81) | Qwen2-Audio (B 65.13) | Voxtral (B 59.75) |
|---|---|---|---|
| B/L disagreement rows (fixes / breaks / wrong->wrong) | 341 (118 / 130 / 93) | 314 (117 / 97 / 100) | 652 (262 / 181 / 209) |
| oracle(B u L) gain | +2.93 | +2.98 | +6.83 |
| oracle of two option rotations (same path count) | higher | higher | higher |
| AUROC on disagreement rows: `DeltaS` / conventional / letter-prior only | 0.556 / 0.573 / 0.533 | 0.682 / - / 0.761 | 0.622 / 0.627 / 0.558 |
| Within-letter-pair residual AUROC of `DeltaS` | 0.555 | 0.612 | 0.591 |
| `perm3_B` (3 rotations averaged) | +0.80 | +4.89 | +2.49 |

* The candidates L adds are almost all B's second choice; two option rotations of the same prompt cover more.
* On Qwen2-Audio the letter-prior-only signal (AUROC 0.76) beats `DeltaS` (0.68): the "acoustic" signal is mostly
  the silence-prior correction of experiment 1 again. Fixing the letter pair leaves 0.55-0.61.
* The frozen rule never stably beats its no-`DeltaS` ablation on any model, and `perm3_B` beats it everywhere at equal
  or lower cost. Classification per model in `DECISION.md`: Omni-3B complementary but unselectable; Qwen2-Audio
  explained by letter prior; Voxtral explained by ordinary confidence / voting.
* `perm3_B` is the baseline every later method must beat; experiment 6 adopts it.

Documents: `DECISION.md`, `SUMMARY.md` (Chinese), `REPORT.html`, `protocol.md` (pre-registration).

## Reproduce

`./run_all.sh` (about 10 min CPU) then `../../.venv/bin/python -m pytest -q tests`. Reads
`../04_question_first_listening/cache/cond_<tag>_<cond>.npz` and `../02_intermediate_layer_lens/cache/perm_<tag>.pt`.

---

## 原始说明（中文）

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
