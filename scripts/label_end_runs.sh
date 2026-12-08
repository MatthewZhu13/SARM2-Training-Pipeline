#!/bin/bash
# Stage labeler with a task-done point (GPU box, ~15 min): 3 seeds on labels/hand_train_end.json, ensemble on test.
cd ~/SARM-Data-Labeling
PY=.venv/bin/python
CFG=configs/hqf_pilot.yaml
for s in 0 1 2; do
  $PY -m sarm_pipeline episode-stage --config $CFG --set run_name=es_end_s$s seed=$((42 + s)) \
    labels.segments_override=labels/hand_train_end.json episode_stage.only_override_episodes=true \
    episode_stage.epochs=200 train.gpu_mem_fraction=0.25 > logs/es_end_s$s.log 2>&1 &
done
wait
$PY - <<PY
from sarm_pipeline.config import load_config
from sarm_pipeline.episode_stage import ensemble_predict
from pathlib import Path
cfg = load_config("$CFG", ["labels.segments_override=labels/hand_train_end.json", "train.gpu_mem_fraction=0.3"])
p = ensemble_predict(cfg, ["es_end_s0", "es_end_s1", "es_end_s2"], "test")
Path("runs/es_end_ens/episode_stage").mkdir(parents=True, exist_ok=True)
p.to_parquet("runs/es_end_ens/episode_stage/predictions_test.parquet")
PY
$PY scripts/eval_task_end.py runs/es_end_ens/episode_stage/predictions_test.parquet runs/es_end_s0/episode_stage/predictions_test.parquet runs/es_hand_ens/episode_stage/predictions_test.parquet
echo LABEL_END_DONE
