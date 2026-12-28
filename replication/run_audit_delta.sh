#!/bin/bash
cd /home/zixiongsu/steering
for tag in q2a_instruct r1aqa qwen25omni omni3b voxtral; do
  extra=""; [ "$tag" = "qwen25omni" ] && extra="--head cache/head_omni7b.pt"
  .venv/bin/python audit_delta.py --cache cache/mmau_$tag.pt --out results/audit_delta_$tag.json $extra > results/audit_delta_$tag.log 2>&1
done
echo done > results/AUDIT_DELTA_DONE
