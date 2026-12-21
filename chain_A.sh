#!/bin/bash
# captions for all three models, both variants, sequentially
cd /home/zixiongsu/steering/TFO-02
for tag in q2a_instruct omni3b voxtral; do
  for v in agnostic aware; do
    ../.venv/bin/python caption.py --tag $tag --variant $v >> logs/caption_${tag}_${v}.log 2>&1
  done
done
touch results/CAPTIONS_DONE
