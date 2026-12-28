#!/bin/bash
cd /home/zixiongsu/steering
tag=r1aqa_P1
echo "== $tag restart $(date)" >> results/step1_run.log
.venv/bin/python cache_multi.py --model mispeech/r1-aqa --family qwen2audio --out cache/mmau_$tag.pt --conditions audio,silence,noise --prompt P1 > cache/run_$tag.log 2>&1
echo "== $tag cache exit $? $(date)" >> results/step1_run.log
.venv/bin/python analyze.py --cache cache/mmau_$tag.pt --out results/analysis_$tag.json > results/analysis_$tag.log 2>&1
echo "== $tag analyze exit $? $(date)" >> results/step1_run.log
.venv/bin/python calib_steer.py --cache cache/mmau_$tag.pt --out results/calib_steer_$tag.json > results/calib_steer_$tag.log 2>&1
echo "== $tag calib exit $? $(date)" >> results/step1_run.log
echo done > results/STEP1_TAIL_DONE
