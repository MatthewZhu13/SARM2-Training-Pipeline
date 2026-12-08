#!/bin/bash
# Final model runs on high_quality_folding (GPU box, ~1-1.5 h): smooth + augmented, 1 expert, cleaned split
# (configs/hqf_pilot.yaml: split.exclude_episodes_file drops episodes missing a stage).
#   final_A_s42        progress model on smooth episodes only            (labels/smooth_hqf_v2.json)
#   final_B_s42/_s43   smooth + borderline with a harmless single flag   (labels/progress_train_hqf.json)
# Each training in its own tmux session; then eval, probes, accepted/rejected.
cd ~/SARM-Data-Labeling
PY=.venv/bin/python
CFG=configs/hqf_pilot.yaml
COMMON="labels.segments_override=labels/hand_ens_all.json train.gpu_mem_fraction=0.3 window.stall_prob=0.15 window.splice_prob=0.15 window.augment_manifest=true reward_model.moe.num_experts=1 reward_model.moe.top_k=1"
declare -A RUN=(
  [final_A_s42]="train.seed=42 window.augment_seed=42 reward_model.train_episodes_file=labels/smooth_hqf_v2.json"
  [final_B_s42]="train.seed=42 window.augment_seed=42 reward_model.train_episodes_file=labels/progress_train_hqf.json"
  [final_B_s43]="train.seed=43 window.augment_seed=43 reward_model.train_episodes_file=labels/progress_train_hqf.json"
)
[ "$1" = "--score-only" ] || for r in final_A_s42 final_B_s42 final_B_s43; do
  rm -f logs/$r.log
  tmux new-session -d -s "$r" "bash -c 'for s in train-stage train-reward eval; do $PY -m sarm_pipeline \$s --config $CFG --set run_name=$r $COMMON ${RUN[$r]} || exit 1; done >> logs/$r.log 2>&1; echo EXIT_CODE=\$? >> logs/$r.log'"
done
all_done() { for r in final_A_s42 final_B_s42 final_B_s43; do grep -q EXIT_CODE logs/$r.log 2>/dev/null || return 1; done; }
until all_done; do sleep 60; done
RUNS="final_A_s42 final_B_s42 final_B_s43"
$PY -m sarm_pipeline.probes --config $CFG --runs $RUNS --smooth labels/smooth_hqf_v2.json --out reports/probes/final --set train.gpu_mem_fraction=0.5
SEP="--config configs/sep_full_folding.yaml"
for r in $RUNS; do $PY -m sarm_pipeline.separation score $SEP --run $r --set train.gpu_mem_fraction=0.5; done
$PY -m sarm_pipeline.separation report $SEP --set separation.report_dir=reports/separation_final \
  --progress runs/final_A_s42/separation/progress.parquet runs/final_B_s42/separation/progress.parquet \
  runs/final_B_s43/separation/progress.parquet runs/sa1e_s42/separation/progress.parquet runs/sarm_hand/separation/progress.parquet \
  runs/baseline_sarm1/progress.parquet
echo FINAL_DONE
