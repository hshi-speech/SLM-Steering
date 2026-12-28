#!/bin/bash
cd /home/zixiongsu/steering
for spec in "Qwen/Qwen2-Audio-7B-Instruct qwen2audio q2a_instruct" "mispeech/r1-aqa qwen2audio r1aqa" "Qwen/Qwen2.5-Omni-3B qwenomni omni3b"; do
  set -- $spec
  echo "=== START $1 $(date) ===" >> cache/run_all.log
  .venv/bin/python cache_multi.py --model $1 --family $2 --out cache/mmau_$3.pt > cache/run_$3.log 2>&1
  echo "cache exit=$? for $3 $(date)" >> cache/run_all.log
  .venv/bin/python analyze.py --cache cache/mmau_$3.pt --out results/analysis_$3.json > results/analysis_$3.log 2>&1
  echo "analysis exit=$? for $3 $(date)" >> cache/run_all.log
done
echo ALL_DONE > cache/ALL_DONE
