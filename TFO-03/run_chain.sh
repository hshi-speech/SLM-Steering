#!/bin/bash
# TFO-03 GPU chain: per model (pre-registered order) smoke -> all conditions -> predictions export -> mechanism probe.
cd /home/zixiongsu/steering/TFO-03; PY=../.venv/bin/python
for t in ${TAGS:-omni3b q2a_instruct voxtral}; do
  $PY smoke.py $t 3 > logs/smoke_$t.log 2>&1
  $PY run_conditions.py --tag $t > logs/run_$t.log 2>&1
  $PY export_preds.py $t >> logs/run_$t.log 2>&1
  $PY mech_probe.py $t > logs/mech_$t.log 2>&1
  touch results/RUN_DONE_$t
done
touch results/CHAIN_DONE
