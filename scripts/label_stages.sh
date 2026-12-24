#!/bin/bash
# Step 1 of the final recipe (GPU box, ~15 min): stage labels for every episode.
# Trains the whole-episode stage labeler (3 seeds) on the 40 Claude-labeled seed episodes (labels/hand_train_end.json,
# done-aware), ensembles them, and writes labels/hand_ens_all_end.json: ensemble stages for all train/val episodes,
# seed labels where they exist, and the blind test labels (labels/test_gold_v3.json) for evaluation only.
#
# Another label set: LABEL_TAG=v4 scripts/label_stages.sh reads labels/claude_{seed,test,done}_v4.json (made by
# scripts/claude_to_recipe.py) and writes only new names: runs es_v4_s0..2 + es_v4_ens, labels/pseudo_v4.json,
# labels/hand_ens_all_v4.json. SEED_LABELS / TEST_LABELS / DONE_TIMES override the three input files.
# With no variables set it runs exactly the original recipe (tag "end").
# A seed file with `_hold` (claude_to_recipe.py --hold, e.g. LABEL_TAG=v5h) adds the labeler's hold head; pseudo.py then
# writes `_hold` into both label files and eval_task_end.py adds hold accuracy / F1 (README "Holds").
#
# CFG=configs/hqf_v6.yaml (default configs/hqf_pilot.yaml) uses another stage list / settings: v6 adds a finishing stage,
# a hold-weighted labeler and a share-matched hold cutoff (README "v6"). The stage-name text embeddings for that list are
# written first (`python -m sarm_pipeline text`, once). LABELER_SET="key=value ..." appends overrides to the three
# labeler trainings only (e.g. episode_stage.hold_pos_weight=1 for an unweighted run under its own tag, reading the v6
# files via SEED_LABELS / TEST_LABELS / DONE_TIMES). For a tag other than "end" the ensemble also writes
# predictions_val.parquet (for scripts/score_holds.py).
set -e
cd ~/SARM-Data-Labeling
PY=.venv/bin/python
CFG=${CFG:-configs/hqf_pilot.yaml}
TAG=${LABEL_TAG:-end}
[[ "$TAG" =~ ^[A-Za-z0-9_]+$ ]] || { echo "bad LABEL_TAG '$TAG'"; exit 1; }
[ -f "$CFG" ] || { echo "missing config $CFG"; exit 1; }
if [ "$TAG" = end ]; then
  [ "$CFG" = configs/hqf_pilot.yaml ] && [ -z "$LABELER_SET" ] || { echo "the original recipe (tag end) takes no CFG/LABELER_SET"; exit 1; }
  # the original recipe's outputs (es_end_*, labels/hand_ens_all_end.json) must not be rebuilt from other inputs
  [ -z "${SEED_LABELS}${TEST_LABELS}${DONE_TIMES}" ] || { echo "SEED_LABELS/TEST_LABELS/DONE_TIMES need a LABEL_TAG"; exit 1; }
  SEED_LABELS=${SEED_LABELS:-labels/hand_train_end.json}
  TEST_LABELS=${TEST_LABELS:-labels/test_gold_v3.json}
  DONE_TIMES=${DONE_TIMES:-labels/done_times.json}
else
  SEED_LABELS=${SEED_LABELS:-labels/claude_seed_$TAG.json}
  TEST_LABELS=${TEST_LABELS:-labels/claude_test_$TAG.json}
  DONE_TIMES=${DONE_TIMES:-labels/claude_done_$TAG.json}
fi
# pseudo.py and the ensemble step call train.setup, which writes config/split/label_stats json into runs/<run_name>;
# the original recipe leaves run_name at the config's (runs/hqf_pilot). Another tag writes them to runs/es_<tag>_ens.
ENS_SET= ENS_PY=
[ "$TAG" = end ] || { ENS_SET=run_name=es_${TAG}_ens; ENS_PY=", \"$ENS_SET\""; }
# the eval scripts get --gold/--done only when the files differ from their defaults (the original commands otherwise)
GOLD_ARG= DONE_ARG= CFG_ARG=
[ "$TEST_LABELS" = labels/test_gold_v3.json ] || GOLD_ARG="--gold $TEST_LABELS"
[ "$DONE_TIMES" = labels/done_times.json ] || DONE_ARG="--done $DONE_TIMES"
[ "$CFG" = configs/hqf_pilot.yaml ] || CFG_ARG="--config $CFG"
for f in "$SEED_LABELS" "$TEST_LABELS" "$DONE_TIMES"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
if [ "$TAG" != end ]; then   # a stale best.pt from an earlier attempt would be used silently
  for s in 0 1 2; do [ ! -e runs/es_${TAG}_s$s ] || { echo "runs/es_${TAG}_s$s exists; remove it first"; exit 1; }; done
fi
echo "[label_stages] tag $TAG: seed $SEED_LABELS, test $TEST_LABELS, done $DONE_TIMES${CFG_ARG:+, config $CFG}${LABELER_SET:+, labeler overrides: $LABELER_SET}"
mkdir -p logs
[ "$CFG" = configs/hqf_pilot.yaml ] || $PY -m sarm_pipeline text --config $CFG   # stage-name embeddings (once)
for s in 0 1 2; do
  $PY -m sarm_pipeline episode-stage --config $CFG --set run_name=es_${TAG}_s$s seed=$((42 + s)) \
    labels.segments_override=$SEED_LABELS episode_stage.only_override_episodes=true \
    episode_stage.epochs=200 train.gpu_mem_fraction=0.25${LABELER_SET:+ $LABELER_SET} > logs/es_${TAG}_s$s.log 2>&1 &
done
for p in $(jobs -p); do wait $p; done   # a failed seed stops the script (plain `wait` returns 0)
$PY -m sarm_pipeline.pseudo --config $CFG --runs es_${TAG}_s0 es_${TAG}_s1 es_${TAG}_s2 \
  --hand $SEED_LABELS --gold $TEST_LABELS --out labels/pseudo_$TAG.json --out-all labels/hand_ens_all_$TAG.json ${ENS_SET:+--set $ENS_SET}
$PY - <<PY
from pathlib import Path
from sarm_pipeline.config import load_config
from sarm_pipeline.episode_stage import ensemble_predict
cfg = load_config("$CFG", ["labels.segments_override=$SEED_LABELS", "train.gpu_mem_fraction=0.3"$ENS_PY])
Path("runs/es_${TAG}_ens/episode_stage").mkdir(parents=True, exist_ok=True)
ensemble_predict(cfg, ["es_${TAG}_s0", "es_${TAG}_s1", "es_${TAG}_s2"], "test").to_parquet("runs/es_${TAG}_ens/episode_stage/predictions_test.parquet")
if "$TAG" != "end":
    ensemble_predict(cfg, ["es_${TAG}_s0", "es_${TAG}_s1", "es_${TAG}_s2"], "val").to_parquet("runs/es_${TAG}_ens/episode_stage/predictions_val.parquet")
PY
CUT_ARG=      # pseudo.py chose a share-matched hold cutoff (episode_stage.hold_share): score holds at it too
grep -q '"_hold_meta"' labels/hand_ens_all_$TAG.json && CUT_ARG="--hold-cutoff labels/hand_ens_all_$TAG.json"
$PY scripts/eval_task_end.py runs/es_${TAG}_ens/episode_stage/predictions_test.parquet $GOLD_ARG $DONE_ARG $CFG_ARG $CUT_ARG
echo LABEL_STAGES_DONE
