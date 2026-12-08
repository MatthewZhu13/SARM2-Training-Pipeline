#!/bin/bash
# Model-design runs on high_quality_folding (GPU box). All use the reproducible setup: smooth episodes
# (labels/smooth_hqf.json) + fixed seeded augmentation table, Claude-label-ensemble stage labels.
#   sa1e_s{42,43,44}  smooth + aug + 1 expert (candidate final model), 3 seeds
#   sam_s{43,44}      smooth + aug + 10-expert MoE (sarm_smooth_aug_m is seed 42), 2 more seeds
#   sam_noent         smooth + aug + MoE with the gate-entropy bonus off (can the router specialise?)
# At most 3 trainings at a time; each in its own tmux session. Then eval, probes, accepted/rejected, router.
cd ~/SARM-Data-Labeling
PY=.venv/bin/python
CFG=configs/hqf_pilot.yaml
COMMON="labels.segments_override=labels/hand_ens_all.json train.gpu_mem_fraction=0.2 window.stall_prob=0.15 window.splice_prob=0.15 window.augment_manifest=true reward_model.train_episodes_file=labels/smooth_hqf.json"
ONE="reward_model.moe.num_experts=1 reward_model.moe.top_k=1"
declare -A RUN=(
  [sa1e_s42]="train.seed=42 window.augment_seed=42 $ONE"
  [sa1e_s43]="train.seed=43 window.augment_seed=43 $ONE"
  [sam_noent]="train.seed=42 window.augment_seed=42 reward_model.moe.lambda_entropy=0"
  [sa1e_s44]="train.seed=44 window.augment_seed=44 $ONE"
  [sam_s43]="train.seed=43 window.augment_seed=43"
  [sam_s44]="train.seed=44 window.augment_seed=44"
)
ORDER="sa1e_s42 sa1e_s43 sam_noent sa1e_s44 sam_s43 sam_s44"
running() { tmux ls 2>/dev/null | grep -c "^d_"; }
for r in $ORDER; do
  while [ "$(running)" -ge 3 ]; do sleep 60; done
  rm -f logs/d_$r.log
  tmux new-session -d -s "d_$r" "bash -c 'for s in train-stage train-reward eval; do $PY -m sarm_pipeline \$s --config $CFG --set run_name=$r $COMMON ${RUN[$r]} || exit 1; done >> logs/d_$r.log 2>&1; echo EXIT_CODE=\$? >> logs/d_$r.log'"
  sleep 30
done
while [ "$(running)" -gt 0 ]; do sleep 60; done
RUNS="$ORDER sarm_smooth_aug_m sarm_1expert sarm_hand"
$PY -m sarm_pipeline.probes --config $CFG --runs $ORDER --smooth labels/smooth_hqf.json --out reports/probes/design --set train.gpu_mem_fraction=0.4
SEP="--config configs/sep_full_folding.yaml"
P=()
for r in $RUNS; do
  [ -f runs/$r/separation/progress.parquet ] || $PY -m sarm_pipeline.separation score $SEP --run $r --set train.gpu_mem_fraction=0.4
  P+=(runs/$r/separation/progress.parquet)
done
$PY -m sarm_pipeline.separation report $SEP --set separation.report_dir=reports/separation_design --progress "${P[@]}"
$PY -m sarm_pipeline.router --run sam_noent sam_s43 --out reports/router
echo DESIGN_DONE
