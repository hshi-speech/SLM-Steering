#!/bin/bash
cd /home/zixiongsu/steering
rm -f results/STEP1_DONE; : > results/step1_run.log
C="audio,silence,noise"
run() { # tag model family extra...
  tag=$1; model=$2; fam=$3; shift 3
  echo "== $tag start $(date)" >> results/step1_run.log
  .venv/bin/python cache_multi.py --model "$model" --family "$fam" --out "cache/mmau_$tag.pt" --conditions $C "$@" > "cache/run_$tag.log" 2>&1
  echo "== $tag cache exit $? $(date)" >> results/step1_run.log
  .venv/bin/python analyze.py --cache "cache/mmau_$tag.pt" --out "results/analysis_$tag.json" > "results/analysis_$tag.log" 2>&1
  echo "== $tag analyze exit $? $(date)" >> results/step1_run.log
}
run q2a_instruct_rot Qwen/Qwen2-Audio-7B-Instruct qwen2audio --rotate
run r1aqa_rot mispeech/r1-aqa qwen2audio --rotate
run qwen25omni_rot Qwen/Qwen2.5-Omni-7B qwenomni --rotate
run omni3b_rot Qwen/Qwen2.5-Omni-3B qwenomni --rotate
run voxtral_rot mistralai/Voxtral-Mini-3B-2507 voxtral --rotate
run q2a_instruct_P1 Qwen/Qwen2-Audio-7B-Instruct qwen2audio --prompt P1
run q2a_instruct_P2 Qwen/Qwen2-Audio-7B-Instruct qwen2audio --prompt P2
run q2a_instruct_P3 Qwen/Qwen2-Audio-7B-Instruct qwen2audio --prompt P3
run r1aqa_P1 mispeech/r1-aqa qwen2audio --prompt P1
echo done > results/STEP1_DONE
