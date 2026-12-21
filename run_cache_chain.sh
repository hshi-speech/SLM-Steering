#!/bin/bash
# TFO-01 formal caches: all cyclic option rotations x {audio, silence, mismatch}, P0 prompt. Sequential (one model fits the GPU at a time).
cd /home/zixiongsu/steering/TFO-01
PY=../.venv/bin/python
for tag in q2a_instruct omni3b voxtral; do
  if [ ! -f cache/perm_${tag}.pt ]; then
    $PY cache_perm.py --tag $tag --out cache/perm_${tag}.pt > logs/cache_perm_${tag}.log 2>&1
  fi
done
touch results/CACHE_PERM_DONE
