#!/bin/bash
# Step 2 of the final recipe (GPU box, ~1 h; run scripts/label_stages.sh first).
# Smoothness flags on the final labels -> SARM2 (stage estimator + reward model) -> evaluation, the after-done check,
# probes (edited episodes) and accepted vs rejected (AUROC). Pass a baseline run name to compare against, e.g.
#   scripts/train_final.sh final_s42 baseline_sarm1
set -e
cd ~/SARM-Data-Labeling
PY=.venv/bin/python
CFG=configs/hqf_pilot.yaml
LAB=labels/hand_ens_all_end.json
RUN=${1:-final_s42}
BASE=${2:-}
mkdir -p logs
$PY -m sarm_pipeline.smoothness --config $CFG --stages $LAB \
  --compare runs/es_end_ens/episode_stage/predictions_test.parquet --out reports/smoothness/hqf_end \
  --label-out labels/smooth_hqf_end.json --progress-out labels/progress_train_hqf_end.json > logs/smooth_$RUN.log 2>&1
SET="run_name=$RUN labels.segments_override=$LAB split.exclude_episodes_file=labels/smooth_hqf_end.json train.gpu_mem_fraction=0.5 \
 window.stall_prob=0.15 window.splice_prob=0.15 window.augment_manifest=true reward_model.moe.num_experts=1 reward_model.moe.top_k=1 \
 reward_model.train_episodes_file=labels/progress_train_hqf_end.json train.seed=42 window.augment_seed=42"
for s in train-stage train-reward eval; do $PY -m sarm_pipeline $s --config $CFG --set $SET >> logs/$RUN.log 2>&1; done
echo EVAL_DONE
CMP=${BASE:+runs/$BASE/eval_test/predictions.parquet}
$PY scripts/eval_after_done.py runs/$RUN/eval_test/predictions.parquet $CMP
$PY scripts/eval_task_end.py runs/$RUN/eval_test/predictions.parquet
$PY -m sarm_pipeline.probes --config $CFG --runs $RUN --smooth labels/smooth_hqf_end.json --out reports/probes/$RUN --set train.gpu_mem_fraction=0.5
SEP="--config configs/sep_full_folding.yaml"
$PY -m sarm_pipeline.separation score $SEP --run $RUN --set train.gpu_mem_fraction=0.5
$PY -m sarm_pipeline.separation report $SEP --set separation.report_dir=reports/separation_$RUN \
  --progress runs/$RUN/separation/progress.parquet ${BASE:+runs/$BASE/progress.parquet}
echo TRAIN_FINAL_DONE
