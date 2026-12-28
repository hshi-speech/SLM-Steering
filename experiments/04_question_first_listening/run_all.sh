#!/bin/bash
# TFO-03 one-click reproduction (needs ../02_intermediate_layer_lens/cache/perm_<tag>.pt and ../02_intermediate_layer_lens/results/{items,pairing_<tag>}.json from TFO-01).
set -e; cd /home/zixiongsu/steering/TFO-03; PY=../.venv/bin/python
$PY -m pytest -q tests                      # prompt / row-alignment unit tests
$PY audit.py                                # section 2: cache audit, native accuracies, debias source check  -> results/audit.json
$PY p0_support.py                           # P0 offline (TFO-01 caches)                                      -> results/p0_<tag>.json, p0_rows_<tag>.npz
./run_chain.sh                              # GPU: smoke -> all conditions -> predictions -> mechanism probe, per model (pre-registered order)
for t in omni3b q2a_instruct voxtral; do $PY export_preds.py $t; $PY score.py $t; done
$PY report_figs.py; $PY report.py           # figs/*.png, REPORT.html, SUMMARY.md
