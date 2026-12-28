#!/bin/bash
# TFO-05 post-hoc additions (config.json "posthoc_additions"): wait for the pre-registered chain, then run the three extra
# variants per model (sdpa), re-score every model, regenerate figures and report. Logs in logs/*posthoc*.log.
cd /home/zixiongsu/steering/TFO-05; PY=../.venv/bin/python
while [ ! -f results/CHAIN_DONE ]; do sleep 120; done
for t in ${TAGS:-omni3b q2a_instruct voxtral}; do
  $PY run_variants.py --tag $t --variants sink_enc_last,sink_enc_all,vti_enc_a01_p075 > logs/run_${t}_posthoc.log 2>&1
done
$PY score.py > logs/score_all.log 2>&1
$PY report_figs.py > logs/figs.log 2>&1
$PY report.py > logs/report.log 2>&1
touch results/POSTHOC_DONE
