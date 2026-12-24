#!/bin/bash
# Step 2 of the final recipe (GPU box, ~1 h; run scripts/label_stages.sh first).
# Smoothness flags on the final labels -> SARM2 (stage estimator + reward model) -> evaluation, the after-done check,
# probes (edited episodes) and accepted vs rejected (AUROC). Pass a baseline run name to compare against, e.g.
#   scripts/train_final.sh final_s42 baseline_sarm1
#
# Another label set: LABEL_TAG=v4 scripts/train_final.sh [run] reads labels/hand_ens_all_v4.json and
# runs/es_v4_ens (from LABEL_TAG=v4 scripts/label_stages.sh), scores against labels/claude_{test,done}_v4.json and
# writes only new names: labels/{smooth,progress_train}_hqf_v4.json, reports/smoothness/hqf_v4, run final_v4_s42
# (default run name for a tag other than "end"), reports/probes/<run>, reports/separation_<run>.
# TEST_LABELS / DONE_TIMES override the two scoring files. With no variables set it runs exactly the original recipe.
# CFG=configs/hqf_v6.yaml (default configs/hqf_pilot.yaml) trains and scores with that config (v6: finishing stage,
# fixed 0.03 share, 20k reward steps); the run saves it as runs/<run>/config.json, which probes, separation and
# render_episode.py read, so they use the v6 stage list too.
# SEP_CFG (default configs/sep_full_folding.yaml) = the accepted-vs-rejected separation config; the box recipe
# (CFG=configs/box_v1.yaml) uses configs/box_bad_noe.yaml after its `separation select` + `embed` (README "Box packing").
set -e
# EXTRA_SET="key=value ..." appends config overrides to SARM2 training + eval (e.g. window.frame_gap=60); give a new
# run name as $1. probes/separation read the run's saved config, so they use the same settings.
cd ~/SARM-Data-Labeling
PY=.venv/bin/python
CFG=${CFG:-configs/hqf_pilot.yaml}
TAG=${LABEL_TAG:-end}
[[ "$TAG" =~ ^[A-Za-z0-9_]+$ ]] || { echo "bad LABEL_TAG '$TAG'"; exit 1; }
[ -f "$CFG" ] || { echo "missing config $CFG"; exit 1; }
[ "$TAG" != end ] || [ "$CFG" = configs/hqf_pilot.yaml ] || { echo "the original recipe (tag end) takes no CFG"; exit 1; }
LAB=labels/hand_ens_all_$TAG.json
if [ "$TAG" = end ]; then
  [ -z "${TEST_LABELS}${DONE_TIMES}" ] || { echo "TEST_LABELS/DONE_TIMES need a LABEL_TAG"; exit 1; }
  TEST_LABELS=${TEST_LABELS:-labels/test_gold_v3.json}
  DONE_TIMES=${DONE_TIMES:-labels/done_times.json}
  RUN=${1:-final_s42}
else
  TEST_LABELS=${TEST_LABELS:-labels/claude_test_$TAG.json}
  DONE_TIMES=${DONE_TIMES:-labels/claude_done_$TAG.json}
  RUN=${1:-final_${TAG}_s42}
fi
ES_PRED=runs/es_${TAG}_ens/episode_stage/predictions_test.parquet
SMOOTH=labels/smooth_hqf_$TAG.json
PROG=labels/progress_train_hqf_$TAG.json
BASE=${2:-}
# the eval scripts get --gold/--done only when the files differ from their defaults (the original commands otherwise)
GOLD_ARG= DONE_ARG= CFG_ARG=
[ "$TEST_LABELS" = labels/test_gold_v3.json ] || GOLD_ARG="--gold $TEST_LABELS"
[ "$DONE_TIMES" = labels/done_times.json ] || DONE_ARG="--done $DONE_TIMES"
[ "$CFG" = configs/hqf_pilot.yaml ] || CFG_ARG="--config $CFG"
for f in "$LAB" "$ES_PRED" "$TEST_LABELS" "$DONE_TIMES"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
[ "$TAG" = end ] || [ ! -e runs/$RUN ] || { echo "runs/$RUN exists; pick another run name"; exit 1; }
echo "[train_final] tag $TAG, run $RUN: labels $LAB, test $TEST_LABELS, done $DONE_TIMES${CFG_ARG:+, config $CFG}"
mkdir -p logs
[ "$CFG" = configs/hqf_pilot.yaml ] || $PY -m sarm_pipeline text --config $CFG   # stage-name embeddings (once)
$PY -m sarm_pipeline.smoothness --config $CFG --stages $LAB \
  --compare $ES_PRED --out reports/smoothness/hqf_$TAG \
  --label-out $SMOOTH --progress-out $PROG > logs/smooth_$RUN.log 2>&1
SET="run_name=$RUN labels.segments_override=$LAB split.exclude_episodes_file=$SMOOTH train.gpu_mem_fraction=0.5 \
 window.stall_prob=0.15 window.splice_prob=0.15 window.augment_manifest=true reward_model.moe.num_experts=1 reward_model.moe.top_k=1 \
 reward_model.train_episodes_file=$PROG train.seed=42 window.augment_seed=42${EXTRA_SET:+ $EXTRA_SET}"
for s in train-stage train-reward eval; do $PY -m sarm_pipeline $s --config $CFG --set $SET >> logs/$RUN.log 2>&1; done
echo EVAL_DONE
CMP=${BASE:+runs/$BASE/eval_test/predictions.parquet}
$PY scripts/eval_after_done.py runs/$RUN/eval_test/predictions.parquet $CMP $DONE_ARG
$PY scripts/eval_task_end.py runs/$RUN/eval_test/predictions.parquet $GOLD_ARG $DONE_ARG $CFG_ARG
$PY -m sarm_pipeline.probes --config $CFG --runs $RUN --smooth $SMOOTH --out reports/probes/$RUN --set train.gpu_mem_fraction=0.5
SEP="--config ${SEP_CFG:-configs/sep_full_folding.yaml}"   # box: SEP_CFG=configs/box_bad_noe.yaml (README "Box packing")
$PY -m sarm_pipeline.separation score $SEP --run $RUN --set train.gpu_mem_fraction=0.5
$PY -m sarm_pipeline.separation report $SEP --set separation.report_dir=reports/separation_$RUN \
  --progress runs/$RUN/separation/progress.parquet ${BASE:+runs/$BASE/progress.parquet}
echo TRAIN_FINAL_DONE
