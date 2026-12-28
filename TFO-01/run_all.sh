#!/bin/bash
# TFO-01 full reproduction. Old caches (../cache/mmau_*.pt) come from the previous round (cache_multi.py).
set -e; cd /home/zixiongsu/steering/TFO-01; PY=../.venv/bin/python
$PY -m pytest -q tests                                  # unit tests
$PY make_items.py                                       # item table (ids, audio hashes, options)
$PY verify_readout.py                                   # section 2 checks on existing caches
for s in q2a_instruct q2a_instruct_rot omni3b omni3b_rot voxtral voxtral_rot; do   # screening: existing single-rotation caches
  $PY predict.py --cache ../cache/mmau_$s.pt --set scr_$s; $PY score.py --set scr_$s --comparators $s; $PY diagnose.py --set scr_$s; done
./run_cache_chain.sh                                    # formal caches: all cyclic rotations x {audio, silence, mismatch} (GPU, ~1 h)
for t in q2a_instruct omni3b voxtral; do
  $PY verify_formal.py $t; $PY predict.py --cache cache/perm_$t.pt --set fml_$t; $PY score.py --set fml_$t; $PY diagnose.py --set fml_$t; done
$PY report_figs.py scr; $PY report_figs.py fml; $PY report.py
