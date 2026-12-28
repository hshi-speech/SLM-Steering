#!/bin/bash
# TFO-04 one-click reproduction (CPU only; reads ../04_question_first_listening/cache and ../02_intermediate_layer_lens/cache).
set -e; cd /home/zixiongsu/steering/TFO-04; PY=../.venv/bin/python
$PY -m pytest -q tests
$PY audit.py                                   # A: alignment, manifest, number checks          -> results/audit.json, cache_manifest.json
$PY complement.py                              # B: disagreement matrices, oracle, controls      -> results/complement_<tag>.json
$PY signals_analysis.py                        # C: signals at disagreement, matching, coverage  -> results/signals_<tag>.json
$PY predict.py                                 # D: label-free predictions (no answer key)       -> results/pred_<tag>.jsonl, pred_meta_<tag>.json
$PY score.py                                   # E: independent scoring + Holm                   -> results/score_<tag>.json, holm.json
$PY report_figs.py && $PY report.py            # figs/*.png, REPORT.html, SUMMARY.md, DECISION.md
