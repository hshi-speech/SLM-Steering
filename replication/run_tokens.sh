#!/bin/bash
cd /home/zixiongsu/steering
rm -f cache/TOK_DONE
run() { echo "== $1 start $(date)" >> cache/run_tokens.log; .venv/bin/python cache_tokens.py --model "$2" --family "$3" --out "cache/tok_$1.pt" > "cache/tok_$1.log" 2>&1; echo "== $1 exit $? $(date)" >> cache/run_tokens.log; }
run q2a_instruct Qwen/Qwen2-Audio-7B-Instruct qwen2audio
run r1aqa mispeech/r1-aqa qwen2audio
run omni7b Qwen/Qwen2.5-Omni-7B qwenomni
run omni3b Qwen/Qwen2.5-Omni-3B qwenomni
run voxtral mistralai/Voxtral-Mini-3B-2507 voxtral
echo done > cache/TOK_DONE
