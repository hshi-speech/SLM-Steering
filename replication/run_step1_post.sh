#!/bin/bash
cd /home/zixiongsu/steering
until [ -f results/STEP1_DONE ]; do sleep 30; done
for tag in q2a_instruct_rot r1aqa_rot qwen25omni_rot omni3b_rot voxtral_rot q2a_instruct_P1 q2a_instruct_P2 q2a_instruct_P3 r1aqa_P1; do
  [ -f cache/mmau_$tag.pt ] && .venv/bin/python calib_steer.py --cache cache/mmau_$tag.pt --out results/calib_steer_$tag.json > results/calib_steer_$tag.log 2>&1
  echo "$tag calib exit $?" >> results/step1_run.log
done
.venv/bin/python figs.py > results/figs.log 2>&1
.venv/bin/python step1_doc.py > results/step1_doc.log 2>&1
echo done > results/STEP1_POST_DONE
