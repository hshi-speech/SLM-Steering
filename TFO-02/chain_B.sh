#!/bin/bash
# flow caches (omni3b, voxtral, then q2a after captions finish), then text-only answering for all targets
cd /home/zixiongsu/steering/TFO-02
../.venv/bin/python cache_flow.py --tag omni3b > logs/flow_omni3b.log 2>&1
../.venv/bin/python cache_flow.py --tag voxtral > logs/flow_voxtral.log 2>&1
while [ ! -f results/CAPTIONS_DONE ]; do sleep 60; done
../.venv/bin/python cache_flow.py --tag q2a_instruct > logs/flow_q2a_instruct.log 2>&1
touch results/FLOW_DONE
for t in q2a_instruct omni3b voxtral; do ../.venv/bin/python answer_text.py --target $t > logs/textans_$t.log 2>&1; done
touch results/TEXTANS_DONE
