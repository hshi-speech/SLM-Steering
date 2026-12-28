#!/bin/bash
cd /home/zixiongsu/steering
rm -f results/INTERV_A_DONE results/INTERV_B_DONE
.venv/bin/python intervene.py --part A --out cache/interv_A_q2a_rot.pt > results/interv_A.log 2>&1; echo "A exit $? $(date)" >> results/interv_run.log; echo done > results/INTERV_A_DONE
.venv/bin/python intervene.py --part B --out cache/interv_B_q2a_rot.pt > results/interv_B.log 2>&1; echo "B exit $? $(date)" >> results/interv_run.log; echo done > results/INTERV_B_DONE
