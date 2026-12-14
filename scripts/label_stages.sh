#!/bin/bash
# Step 1 of the final recipe (GPU box, ~15 min): stage labels for every episode.
# Trains the whole-episode stage labeler (3 seeds) on the 40 Claude-labeled seed episodes (labels/hand_train_end.json,
# done-aware), ensembles them, and writes labels/hand_ens_all_end.json: ensemble stages for all train/val episodes,
# seed labels where they exist, and the blind test labels (labels/test_gold_v3.json) for evaluation only.
set -e
cd ~/SARM-Data-Labeling
PY=.venv/bin/python
CFG=configs/hqf_pilot.yaml
mkdir -p logs
for s in 0 1 2; do
  $PY -m sarm_pipeline episode-stage --config $CFG --set run_name=es_end_s$s seed=$((42 + s)) \
    labels.segments_override=labels/hand_train_end.json episode_stage.only_override_episodes=true \
    episode_stage.epochs=200 train.gpu_mem_fraction=0.25 > logs/es_end_s$s.log 2>&1 &
done
wait
$PY -m sarm_pipeline.pseudo --config $CFG --runs es_end_s0 es_end_s1 es_end_s2 \
  --hand labels/hand_train_end.json --gold labels/test_gold_v3.json --out labels/pseudo_end.json --out-all labels/hand_ens_all_end.json
$PY - <<PY
from pathlib import Path
from sarm_pipeline.config import load_config
from sarm_pipeline.episode_stage import ensemble_predict
cfg = load_config("$CFG", ["labels.segments_override=labels/hand_train_end.json", "train.gpu_mem_fraction=0.3"])
Path("runs/es_end_ens/episode_stage").mkdir(parents=True, exist_ok=True)
ensemble_predict(cfg, ["es_end_s0", "es_end_s1", "es_end_s2"], "test").to_parquet("runs/es_end_ens/episode_stage/predictions_test.parquet")
PY
$PY scripts/eval_task_end.py runs/es_end_ens/episode_stage/predictions_test.parquet
echo LABEL_STAGES_DONE
