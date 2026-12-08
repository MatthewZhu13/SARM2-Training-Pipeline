#!/bin/bash
# Final SARM2 with task-done labels (GPU box, ~1 h): smoothness on the new labels, retrain the final configuration,
# then evaluation, the after-done check, probes and accepted vs rejected.
cd ~/SARM-Data-Labeling
PY=.venv/bin/python
CFG=configs/hqf_pilot.yaml
LAB=labels/hand_ens_all_end.json
$PY -m sarm_pipeline.smoothness --config $CFG --set split.exclude_episodes_file=null --stages $LAB \
  --compare runs/es_end_ens/episode_stage/predictions_test.parquet --out reports/smoothness/hqf_end \
  --label-out labels/smooth_hqf_end.json --progress-out labels/progress_train_hqf_end.json > logs/smooth_end.log 2>&1 || exit 1
RUN=final_end_s42
SET="run_name=$RUN labels.segments_override=$LAB split.exclude_episodes_file=labels/smooth_hqf_end.json train.gpu_mem_fraction=0.5 \
 window.stall_prob=0.15 window.splice_prob=0.15 window.augment_manifest=true reward_model.moe.num_experts=1 reward_model.moe.top_k=1 \
 reward_model.train_episodes_file=labels/progress_train_hqf_end.json train.seed=42 window.augment_seed=42"
for s in train-stage train-reward eval; do $PY -m sarm_pipeline $s --config $CFG --set $SET >> logs/$RUN.log 2>&1 || { echo "$s failed"; exit 1; }; done
echo EVAL_DONE
$PY scripts/eval_after_done.py runs/$RUN/eval_test/predictions.parquet runs/final_B_s42/eval_test/predictions.parquet
$PY scripts/eval_task_end.py runs/$RUN/eval_test/predictions.parquet runs/final_B_s42/eval_test/predictions.parquet
$PY -m sarm_pipeline.probes --config $CFG --runs $RUN --smooth labels/smooth_hqf_end.json --out reports/probes/end --set train.gpu_mem_fraction=0.5
SEP="--config configs/sep_full_folding.yaml"
$PY -m sarm_pipeline.separation score $SEP --run $RUN --set train.gpu_mem_fraction=0.5
$PY -m sarm_pipeline.separation report $SEP --set separation.report_dir=reports/separation_end \
  --progress runs/$RUN/separation/progress.parquet runs/final_B_s42/separation/progress.parquet runs/baseline_sarm1/progress.parquet
echo END_RETRAIN_DONE
