#!/bin/bash
cd /home/zixiongsu/steering
until [ -f results/INTERV_B_DONE ]; do sleep 60; done
rm -f results/CD_DONE
.venv/bin/python cd_open.py --part pope --limit 12 --out results/cd_pope_smoke.json > results/cd_pope_smoke.log 2>&1; echo "pope smoke exit $? $(date)" >> results/cd_run.log
.venv/bin/python cd_open.py --part gen --limit 4 --out results/cd_gen_smoke.json > results/cd_gen_smoke.log 2>&1; echo "gen smoke exit $? $(date)" >> results/cd_run.log
.venv/bin/python cd_open.py --part pope --out results/cd_pope.json > results/cd_pope.log 2>&1; echo "pope exit $? $(date)" >> results/cd_run.log
.venv/bin/python cd_open.py --part gen --out results/cd_gen.json > results/cd_gen.log 2>&1; echo "gen exit $? $(date)" >> results/cd_run.log
echo done > results/CD_DONE
