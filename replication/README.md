# Rounds 0-3: replication, information audit, controls, three designs

Run from the project root (scripts hard-code `/home/zixiongsu/steering`; see the top-level README).

| Step | Scripts | Outputs (`results/`) |
|---|---|---|
| Cache final-position residuals, letter logits, head audio-attention under audio / silence / noise / reverse | `cache_multi.py` (`mmau_cache.py` is the Omni-7B-only first version), `run_all.sh`, `run_step1.sh` (rotated order, prompts P1-P3) | `cache/mmau_<tag>.pt` (not committed) |
| Replication analysis: paper method with 5-fold CV, random head sets, listening AUC, oracle variants | `analyze.py`, `compare.py`, `subcat.py`, `headlm.py` | `analysis_<tag>.json`, `README.md` |
| Letter-prior calibration vs steering over a beta grid | `calib_steer.py`, `run_step1_post.sh` | `calib_steer_<tag>.json` |
| Step-1 document and figures | `step1_doc.py`, `figs.py`, `make_report.py` | `ANALYSIS.md`, `figs/`, `report.html` |
| Audio-token caches for question-free probes | `cache_tokens.py`, `run_tokens.sh` | `cache/tok_<tag>.pt` (not committed) |
| Information audit: readout gap, content probes (+ text-only control), delta composition, gap decomposition, cross-model summary | `audit_readout.py`, `audit_content.py`, `audit_content_ctrl.py`, `audit_delta.py`, `audit_gap_decomp.py`, `audit_compare.py`, `probes.py`, `embed_options.py`, `run_audit_*.sh` | `audit_*.json`, `AUDIT.md` (via `audit_doc.py`) |
| Design A (attention boost) and B (in-span steering) on rotated Qwen2-Audio | `intervene.py`, `eval_interv.py`, `run_interv.sh` | `eval_interv_A.json`, `eval_interv_B.json` |
| Design C (contrastive decoding: letter MCQ, audio-POPE, open generation) | `cd_open.py`, `eval_cd.py`, `run_cd.sh` | `cd_pope.json`, `cd_gen.json`, `eval_cd.json` |
| Designs document | `designs_doc.py` | `DESIGNS.md` |

`SUMMARY.md` (Chinese) summarises rounds 0-3; `STEERING_BRIEF.md` (Chinese) is the cross-round discussion brief.
