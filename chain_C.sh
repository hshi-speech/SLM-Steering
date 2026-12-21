#!/bin/bash
# recovery chain: Voxtral captions (tokenizer eos bug fixed), then text-only answering for all targets once the Qwen2-Audio flow cache exists
cd /home/zixiongsu/steering/TFO-02
for v in agnostic aware; do ../.venv/bin/python caption.py --tag voxtral --variant $v >> logs/caption_voxtral_${v}_retry.log 2>&1; done
touch results/CAPTIONS_DONE
while [ ! -f cache/flow_q2a_instruct.pt ]; do sleep 30; done
touch results/FLOW_DONE
for t in q2a_instruct omni3b voxtral; do ../.venv/bin/python answer_text.py --target $t > logs/textans_$t.log 2>&1; done
touch results/TEXTANS_DONE
