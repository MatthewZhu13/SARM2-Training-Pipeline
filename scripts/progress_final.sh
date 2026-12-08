#!/bin/bash
# Reproducible progress-model run and the comparisons (GPU box). Each training job runs in its own tmux
# session (stopping one never takes the others down); this driver only waits on their logs.
#   sarm_smooth_aug_m  reward model on labels/smooth_hqf.json + fixed seeded augmentation table
#   sarm_1expert       (resumed) single-expert reward model, for the router question
#   sarm_win12         12-step window, started after sarm_smooth_aug_m to keep the main run fast
cd ~/SARM-Data-Labeling
PY=.venv/bin/python
CFG=configs/hqf_pilot.yaml
BASE="labels.segments_override=labels/hand_ens_all.json"
AUGM="window.stall_prob=0.15 window.splice_prob=0.15 window.augment_manifest=true"
job() {  # job <name> <commands...>: run in its own tmux session, append EXIT_CODE to logs/<name>.log
  local name=$1; shift
  tmux new-session -d -s "$name" "bash -c '$* >> logs/$name.log 2>&1; echo EXIT_CODE=\$? >> logs/$name.log'"
}
done_() { grep -q "EXIT_CODE" logs/$1.log 2>/dev/null; }
mkdir -p logs
rm -f logs/sarm_smooth_aug_m.log
job sarm_smooth_aug_m "for s in train-stage train-reward eval; do $PY -m sarm_pipeline \$s --config $CFG --set run_name=sarm_smooth_aug_m $BASE train.gpu_mem_fraction=0.4 $AUGM reward_model.train_episodes_file=labels/smooth_hqf.json || exit 1; done"
done_ sarm_1expert || job sarm_1expert "$PY -m sarm_pipeline train-reward --resume --config $CFG --set run_name=sarm_1expert $BASE train.gpu_mem_fraction=0.3 reward_model.moe.num_experts=1 reward_model.moe.top_k=1 && $PY -m sarm_pipeline eval --config $CFG --set run_name=sarm_1expert $BASE train.gpu_mem_fraction=0.3 reward_model.moe.num_experts=1 reward_model.moe.top_k=1"
until done_ sarm_smooth_aug_m; do sleep 60; done
rm -f logs/sarm_win12.log
job sarm_win12 "for s in train-stage train-reward eval; do $PY -m sarm_pipeline \$s --config $CFG --set run_name=sarm_win12 $BASE train.gpu_mem_fraction=0.3 window.n_obs_steps=12 || exit 1; done"
# main result first: probes + accepted/rejected for the reproducible run vs the current model
SEP="--config configs/sep_full_folding.yaml"
score_sep() { [ -f runs/$1/separation/progress.parquet ] || $PY -m sarm_pipeline.separation score $SEP --run $1 --set train.gpu_mem_fraction=0.3; }
$PY -m sarm_pipeline.probes --config $CFG --runs sarm_hand sarm_smooth_aug_m --smooth labels/smooth_hqf.json --out reports/probes/hqf --set train.gpu_mem_fraction=0.3
score_sep sarm_smooth_aug_m
$PY -m sarm_pipeline.separation report $SEP --set separation.report_dir=reports/separation_v2 \
  --progress runs/sarm_hand/separation/progress.parquet runs/sarm_smooth_aug_m/separation/progress.parquet runs/baseline_sarm1/progress.parquet
echo MAIN_DONE
# client: same method, 5-fold CV
PREFIX=client_aug SKIP_ES=1 EXTRA="$AUGM reward_model.train_episodes_file=labels/client_smooth.json train.gpu_mem_fraction=0.12" \
  bash scripts/client_cv.sh > logs/client_aug_cv.log 2>&1
# side experiments (task 5)
until done_ sarm_1expert && done_ sarm_win12; do sleep 60; done
for r in sarm_1expert sarm_win12; do score_sep $r; done
$PY -m sarm_pipeline.probes --config $CFG --runs sarm_1expert sarm_win12 --smooth labels/smooth_hqf.json --out reports/probes/hqf_side --set train.gpu_mem_fraction=0.3
$PY -m sarm_pipeline.separation report $SEP --set separation.report_dir=reports/separation_v2 \
  --progress runs/sarm_hand/separation/progress.parquet runs/sarm_smooth_aug_m/separation/progress.parquet \
  runs/sarm_1expert/separation/progress.parquet runs/sarm_win12/separation/progress.parquet runs/baseline_sarm1/progress.parquet
$PY -m sarm_pipeline.router --run sarm_hand sarm_smooth_aug_m sarm_win12 --out reports/router
echo PROGRESS_FINAL_DONE
