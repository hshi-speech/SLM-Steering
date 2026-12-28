#!/bin/bash
# TFO-05 GPU chain per model: eager captures -> prepare -> MATA (eager/mata) -> sdpa variants -> VTI calibration + variants -> score
cd /home/zixiongsu/steering/TFO-05; PY=../.venv/bin/python
for t in ${TAGS:-omni3b q2a_instruct voxtral}; do
  $PY run_variants.py --tag $t --variants B_eager,G_eager > logs/run_${t}_eager.log 2>&1
  $PY prepare.py $t > logs/prepare_$t.log 2>&1
  $PY run_variants.py --tag $t --variants mata_main,mata_sil,mata_a005,mata_a02,mata_lit > logs/run_${t}_mata.log 2>&1
  $PY run_variants.py --tag $t --variants blur_S,blur_8,blur_30,crop_XC_rel,crop_C_rel,crop_C_rand,sink_neutralize,prompt_elim,prompt_acoustic,prompt_counterfactual,prompt_P3 > logs/run_${t}_sdpa.log 2>&1
  $PY vti_calib.py --tag $t --ratio 0.75 > logs/vti_calib_${t}_p075.log 2>&1
  $PY vti_calib.py --tag $t --ratio 0.50 > logs/vti_calib_${t}_p050.log 2>&1
  $PY run_variants.py --tag $t --variants vti_enc_a05_p075,vti_enc_a02_p075,vti_enc_a10_p075,vti_enc_a05_p050,vti_proj_a05_p075,vti_proj_a02_p075 > logs/run_${t}_vti.log 2>&1
  $PY score.py $t > logs/score_$t.log 2>&1
  touch results/RUN_DONE_$t
done
touch results/CHAIN_DONE
