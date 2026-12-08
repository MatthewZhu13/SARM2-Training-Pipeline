#!/bin/bash
# Stage-accuracy experiments on the final configuration (GPU box, ~1 h). Compared with final_B_s42.
#   stg_w    rare-stage class weights + soft stage targets within ±1 s of a stage change
#   stg_wt   the same + elapsed time (seconds since episode start) as an input
cd ~/SARM-Data-Labeling
PY=.venv/bin/python
CFG=configs/hqf_pilot.yaml
FINAL="labels.segments_override=labels/hand_ens_all.json train.gpu_mem_fraction=0.4 window.stall_prob=0.15 window.splice_prob=0.15 window.augment_manifest=true reward_model.moe.num_experts=1 reward_model.moe.top_k=1 reward_model.train_episodes_file=labels/progress_train_hqf.json train.seed=42 window.augment_seed=42"
W="stage_model.class_weight=sqrt_inv stage_model.soft_boundary_s=1.0"
declare -A RUN=([stg_w]="$W" [stg_wt]="$W window.elapsed_time=true")
for r in stg_w stg_wt; do
  rm -f logs/$r.log
  tmux new-session -d -s "$r" "bash -c 'for s in train-stage train-reward eval; do $PY -m sarm_pipeline \$s --config $CFG --set run_name=$r $FINAL ${RUN[$r]} || exit 1; done >> logs/$r.log 2>&1; echo EXIT_CODE=\$? >> logs/$r.log'"
done
all_done() { for r in stg_w stg_wt; do grep -q EXIT_CODE logs/$r.log 2>/dev/null || return 1; done; }
until all_done; do sleep 60; done
$PY -m sarm_pipeline.probes --config $CFG --runs stg_w stg_wt --smooth labels/smooth_hqf_v2.json --out reports/probes/stage_exp --set train.gpu_mem_fraction=0.5
SEP="--config configs/sep_full_folding.yaml"
for r in stg_w stg_wt; do $PY -m sarm_pipeline.separation score $SEP --run $r --set train.gpu_mem_fraction=0.5; done
$PY -m sarm_pipeline.separation report $SEP --set separation.report_dir=reports/separation_stage_exp \
  --progress runs/stg_w/separation/progress.parquet runs/stg_wt/separation/progress.parquet runs/final_B_s42/separation/progress.parquet
echo STAGE_EXP_DONE
