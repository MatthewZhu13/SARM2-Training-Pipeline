#!/bin/bash
# Progress-model experiments on high_quality_folding (GPU box, ~1.5 h; run in tmux):
#   sarm_aug         stall + splice augmentation
#   sarm_smooth_aug  same, reward model trained on smooth episodes only (sarm_pipeline/smoothness.py)
#   sarm_win12       12-step window (~11 s of history) instead of 6, no new augmentation
# then edited-episode probes for these and sarm_hand, and accepted-vs-rejected scoring.
cd ~/SARM-Data-Labeling
PY=.venv/bin/python
CFG=configs/hqf_pilot.yaml
BASE="labels.segments_override=labels/hand_ens_all.json train.gpu_mem_fraction=0.25"
AUG="window.stall_prob=0.15 window.splice_prob=0.15"
SMOOTH=reports/smoothness/hqf/smooth_episodes.json
[ -f $SMOOTH ] || $PY -m sarm_pipeline.smoothness --config $CFG --stages labels/hand_ens_all.json --out reports/smoothness/hqf
declare -A SETS=(
  [sarm_aug]="$AUG"
  [sarm_smooth_aug]="$AUG reward_model.train_episodes_file=$SMOOTH"
  [sarm_win12]="window.n_obs_steps=12"
)
mkdir -p logs
for run in "${!SETS[@]}"; do
  (
    for step in train-stage train-reward eval; do
      $PY -m sarm_pipeline $step --config $CFG --set run_name=$run $BASE ${SETS[$run]} || exit 1
    done
  ) > logs/$run.log 2>&1 &
done
wait
RUNS="sarm_hand sarm_aug sarm_smooth_aug sarm_win12"
$PY -m sarm_pipeline.probes --config $CFG --runs $RUNS --smooth $SMOOTH --out reports/probes/hqf --set train.gpu_mem_fraction=0.5
SEP="--config configs/sep_full_folding.yaml"
P=()
for run in $RUNS; do
  [ -f runs/$run/separation/progress.parquet ] || $PY -m sarm_pipeline.separation score $SEP --run $run --set train.gpu_mem_fraction=0.5
  P+=(runs/$run/separation/progress.parquet)
done
$PY -m sarm_pipeline.separation report $SEP --set separation.report_dir=reports/separation_v2 \
  --progress "${P[@]}" runs/hqf_pilot/separation/progress.parquet runs/baseline_sarm1/progress.parquet
echo PROGRESS_EXP_DONE
