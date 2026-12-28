#!/bin/bash
cd /home/zixiongsu/steering
rm -f results/AUDIT_READOUT_DONE
for tag in q2a_instruct r1aqa qwen25omni omni3b voxtral; do
  extra=""; [ "$tag" = "qwen25omni" ] && extra="--head cache/head_omni7b.pt"
  .venv/bin/python audit_readout.py --cache cache/mmau_$tag.pt --out results/audit_readout_$tag.json $extra > results/audit_readout_$tag.log 2>&1
  echo "$tag exit $?" >> results/audit_readout_run.log
done
echo done > results/AUDIT_READOUT_DONE
