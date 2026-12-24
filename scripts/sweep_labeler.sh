#!/bin/bash
# Screen stage-labeler variants on the v4 Claude labels (GPU box). One seed (42) per variant, runs es_v4x_<variant>.
#
#   scripts/sweep_labeler.sh                  # every variant below
#   scripts/sweep_labeler.sh base sub5 dec_done1   # only these
#   DRY_RUN=1 scripts/sweep_labeler.sh        # print the commands, run nothing (works on the laptop)
#
# Training variants run like one seed of `LABEL_TAG=v4 scripts/label_stages.sh` (40 seed episodes, 200 epochs) plus
# their --set overrides, BATCH (default 4) at a time with train.gpu_mem_fraction 0.25; each writes its own
# runs/es_v4x_<v>/episode_stage/predictions_test.parquet. Decoding variants train nothing: they re-decode the test
# set with ensemble_predict from `base` (= runs/es_v4x_base, 1 seed) or `ens3` (runs/es_v4_s0..2, the recipe's
# 3-seed ensemble) with other decoding settings. `selftrain` first writes confident ensemble labels for train
# episodes (es_v4_s0..2) to runs/es_v4x_selftrain/selftrain_labels.json, then trains on them + the seeds.
# Then every es_v4x_* run with test predictions (and the recipe's es_v4_ens for reference) is scored with
# sarm_pipeline.labeler_score into reports/sweep_labeler_v4/summary.{csv,md}.
# Refuses to start if any selected run directory exists; a failed job stops the script after its batch.
set -eo pipefail
shopt -s nullglob
cd "$(dirname "$0")/.."
PY=.venv/bin/python
CFG=configs/hqf_pilot.yaml
TAG=v4
P=es_${TAG}x_                                   # run name prefix
SEED_LABELS=labels/claude_seed_$TAG.json
TEST_LABELS=labels/claude_test_$TAG.json
DONE_TIMES=labels/claude_done_$TAG.json
ENS_RUNS=(es_${TAG}_s0 es_${TAG}_s1 es_${TAG}_s2)    # the recipe's labeler runs (scripts/label_stages.sh)
OUT=reports/sweep_labeler_$TAG
BATCH=${BATCH:-4}
KEEP_FRAC=${KEEP_FRAC:-0.7}                     # selftrain: share of train episodes kept, most confident first
DRY_RUN=${DRY_RUN:-}
COMMON=(labels.segments_override=$SEED_LABELS episode_stage.only_override_episodes=true
        episode_stage.epochs=200 train.gpu_mem_fraction=0.25 seed=42)

# name|--set overrides on top of COMMON (space-separated; no spaces inside a value)
TRAIN=(
  "base|"
  "sub5|episode_stage.subsample=5"
  "cw_done2|episode_stage.class_weights=[1,1,1,1,1,2]"
  "cw_hold|episode_stage.class_weights=[1,1,1.5,1.5,1,2]"
  "bnd2|episode_stage.boundary_weight=2"
  "bnd4_late|episode_stage.boundary_weight=4 episode_stage.boundary_radius_s=1.5 episode_stage.boundary_into=[3,4,5]"
  "wrist|episode_stage.cameras=[left,right]"
  "top|episode_stage.cameras=[top]"
  "notime|episode_stage.time_features=false"
  "vel|episode_stage.state_velocity_s=0.5"
  "ls0|episode_stage.label_smoothing=0.0"
  # ~8x the training episodes: 40 epochs keep the optimizer steps (and time) near the others' 200
  # class-weight check with 3 seeds (cw_done2 above is seed 42 of weight 2); seed= after COMMON's seed=42 wins
  "cw15_s42|episode_stage.class_weights=[1,1,1,1,1,1.5]"
  "cw15_s43|episode_stage.class_weights=[1,1,1,1,1,1.5] seed=43"
  "cw15_s44|episode_stage.class_weights=[1,1,1,1,1,1.5] seed=44"
  "cw2_s43|episode_stage.class_weights=[1,1,1,1,1,2] seed=43"
  "cw2_s44|episode_stage.class_weights=[1,1,1,1,1,2] seed=44"
  "selftrain|episode_stage.extra_train_labels=runs/${P}selftrain/selftrain_labels.json episode_stage.extra_train_weight=0.5 episode_stage.epochs=40"
)
# name|source (base or ens3)|--set overrides. stage_bias: per 1/3-s step, classes [first, slide, second, third,
# final, done]; + on done ends the final fold earlier, + on second/third holds them longer (later third/final start)
DECODE=(
  "dec_done05|base|episode_stage.decode_stage_bias=[0,0,0,0,0,0.5]"
  "dec_done1|base|episode_stage.decode_stage_bias=[0,0,0,0,0,1]"
  "dec_done2|base|episode_stage.decode_stage_bias=[0,0,0,0,0,2]"
  "dec_hold05|base|episode_stage.decode_stage_bias=[0,0,0.5,0.5,0,0]"
  "dec_both|base|episode_stage.decode_stage_bias=[0,0,0.5,0.5,0,1]"
  "ens3_done05|ens3|episode_stage.decode_stage_bias=[0,0,0,0,0,0.5]"
  "ens3_done1|ens3|episode_stage.decode_stage_bias=[0,0,0,0,0,1]"
  "ens3_done2|ens3|episode_stage.decode_stage_bias=[0,0,0,0,0,2]"
  "ens3_hold05|ens3|episode_stage.decode_stage_bias=[0,0,0.5,0.5,0,0]"
  "ens3_both|ens3|episode_stage.decode_stage_bias=[0,0,0.5,0.5,0,1]"
  # 3-seed class-weight ensembles (source = run suffixes joined by +), without and with the done decode bias
  "ens_cw15|cw15_s42+cw15_s43+cw15_s44|"
  "ens_cw15_dec1|cw15_s42+cw15_s43+cw15_s44|episode_stage.decode_stage_bias=[0,0,0,0,0,1]"
  "ens_cw2|cw_done2+cw2_s43+cw2_s44|"
  "ens_cw2_dec1|cw_done2+cw2_s43+cw2_s44|episode_stage.decode_stage_bias=[0,0,0,0,0,1]"
)
# decode-only: ensemble_predict(cfg, runs, "test") -> runs/<run>/episode_stage/predictions_test.parquet
DECODE_PY='
import sys
from pathlib import Path
from sarm_pipeline.config import load_config
from sarm_pipeline.episode_stage import ensemble_predict
cfg_path, run, runs, *overrides = sys.argv[1:]
cfg = load_config(cfg_path, overrides + ["run_name=" + run])
out = Path(cfg.output_dir) / run / "episode_stage"
out.mkdir(parents=True, exist_ok=True)
ensemble_predict(cfg, runs.split(","), "test").to_parquet(out / "predictions_test.parquet")
print("[decode] wrote", out / "predictions_test.parquet", "from", runs)
'
SELFTRAIN_PY='
import json, sys
from pathlib import Path
from sarm_pipeline.config import load_config
from sarm_pipeline.episode_stage import confident_segments, ensemble_predict
cfg_path, run, runs, keep, seed_file, *overrides = sys.argv[1:]
cfg = load_config(cfg_path, overrides + ["run_name=" + run])
seed = {int(k) for k in json.loads(Path(seed_file).read_text()) if not k.startswith("_")}
preds = ensemble_predict(cfg, runs.split(","), "train", confidence=True)
segs, conf = confident_segments(preds, list(cfg.stages.names), float(keep), exclude=seed)
if not segs:
    sys.exit("[selftrain] no train episode kept (none decoded with every stage)")
out = Path(cfg.output_dir) / run
meta = {"_notes": f"train episodes (not in {seed_file}) decoded by the ensemble of {runs}; the {keep} most "
                  f"confident of {len(conf)} with every stage. Built by scripts/sweep_labeler.sh."}
(out / "selftrain_labels.json").write_text(json.dumps({**meta, **{str(k): v for k, v in segs.items()}}))
conf.rename("mean_confidence").to_csv(out / "selftrain_confidence.csv")
print(f"[selftrain] {len(segs)} of {len(conf)} train episodes -> {out}/selftrain_labels.json")
'

show() { printf '%q ' "$@"; echo; }
want() {                                         # is variant $1 selected?
  [ ${#SELECTED[@]} -eq 0 ] && return 0
  local s; for s in "${SELECTED[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1
}
SELECTED=("$@")
declare -a JOBS_T JOBS_D
known=" "
for spec in "${TRAIN[@]}"; do n=${spec%%|*}; known+="$n "; want "$n" && JOBS_T+=("$spec"); done
for spec in "${DECODE[@]}"; do n=${spec%%|*}; known+="$n "; want "$n" && JOBS_D+=("$spec"); done
for s in "${SELECTED[@]}"; do [[ "$known" == *" $s "* ]] || { echo "unknown variant '$s'; known:$known"; exit 1; }; done

# ---- checks before anything runs
for f in "$SEED_LABELS" "$TEST_LABELS" "$DONE_TIMES"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
for spec in "${JOBS_T[@]}" "${JOBS_D[@]}"; do
  n=${spec%%|*}
  [ ! -e "runs/$P$n" ] || { echo "runs/$P$n exists; remove it first (refusing to overwrite)"; exit 1; }
done
need_ens=
for spec in "${JOBS_D[@]}"; do [ "$(cut -d'|' -f2 <<< "$spec")" = ens3 ] && need_ens=1; done
want selftrain && need_ens=1
if [ -n "$need_ens" ]; then
  for r in "${ENS_RUNS[@]}"; do
    [ -f "runs/$r/episode_stage/best.pt" ] || [ -n "$DRY_RUN" ] || { echo "missing runs/$r/episode_stage/best.pt (LABEL_TAG=$TAG scripts/label_stages.sh)"; exit 1; }
  done
fi
for spec in "${JOBS_D[@]}"; do                   # a run-list decode needs its runs trained (now or earlier)
  src=$(cut -d'|' -f2 <<< "$spec"); [ "$src" = ens3 ] || [ "$src" = base ] || [ -n "$DRY_RUN" ] && continue
  for r in ${src//+/ }; do
    want "$r" || [ -f "runs/$P$r/episode_stage/best.pt" ] || { echo "${spec%%|*} needs runs/$P$r (select '$r' too)"; exit 1; }
  done
done
for spec in "${JOBS_D[@]}"; do                   # a base-sourced decode needs base trained (now or earlier)
  if [ "$(cut -d'|' -f2 <<< "$spec")" = base ] && ! want base && [ ! -f "runs/${P}base/episode_stage/best.pt" ] && [ -z "$DRY_RUN" ]; then
    echo "${spec%%|*} needs runs/${P}base (select 'base' too)"; exit 1
  fi
done
[ -n "$DRY_RUN" ] || mkdir -p logs "$OUT"

# ---- run the variants of one kind (train / decode), BATCH at a time; wait for each job, stop if any failed
run_batches() {
  local kind=$1; shift
  local specs=("$@") i j
  for ((i = 0; i < ${#specs[@]}; i += BATCH)); do
    local pids=() names=()
    [ -z "$DRY_RUN" ] || echo "# $kind batch $((i / BATCH + 1)) (parallel, then wait)"
    for ((j = i; j < i + BATCH && j < ${#specs[@]}; j++)); do
      local spec=${specs[$j]} name ov src cmd
      name=${spec%%|*}
      if [ "$kind" = train ]; then
        ov=${spec#*|}
        read -ra extra <<< "$ov"
        cmd=($PY -m sarm_pipeline episode-stage --config $CFG --set run_name=$P$name "${COMMON[@]}" "${extra[@]}")
      else
        src=$(cut -d'|' -f2 <<< "$spec"); ov=$(cut -d'|' -f3- <<< "$spec")
        read -ra extra <<< "$ov"
        if [ "$src" = ens3 ]; then runs=$(IFS=,; echo "${ENS_RUNS[*]}")
        elif [ "$src" = base ]; then runs=${P}base
        else runs=$P${src//+/,$P}; fi
        cmd=($PY -c "$DECODE_PY" $CFG $P$name "$runs" "${COMMON[@]}" "${extra[@]}")
      fi
      if [ -n "$DRY_RUN" ]; then
        [ "$kind" = train ] && show "${cmd[@]}" || show $PY -c '<DECODE_PY>' "${cmd[@]:3}"
        echo "    > logs/$P$name.log"
        continue
      fi
      echo "[sweep] start $P$name ($kind)"
      "${cmd[@]}" > "logs/$P$name.log" 2>&1 &
      pids+=($!); names+=("$P$name")
    done
    local fail=0 k
    for k in "${!pids[@]}"; do
      if wait "${pids[$k]}"; then echo "[sweep] done ${names[$k]}"
      else echo "[sweep] FAILED ${names[$k]}: see logs/${names[$k]}.log"; fail=1; fi
    done
    [ $fail = 0 ] || { echo "[sweep] stopping: a job failed"; exit 1; }
  done
}

# ---- self-training labels (before the training batches)
if want selftrain; then
  ens=$(IFS=,; echo "${ENS_RUNS[*]}")
  cmd=($PY -c "$SELFTRAIN_PY" $CFG ${P}selftrain "$ens" $KEEP_FRAC $SEED_LABELS "${COMMON[@]}")
  if [ -n "$DRY_RUN" ]; then show $PY -c '<SELFTRAIN_PY>' "${cmd[@]:3}"; echo "    > logs/${P}selftrain_labels.log"
  else
    echo "[sweep] self-training labels from ${ENS_RUNS[*]}"
    "${cmd[@]}" > logs/${P}selftrain_labels.log 2>&1 || { echo "[sweep] FAILED: logs/${P}selftrain_labels.log"; exit 1; }
  fi
fi
[ ${#JOBS_T[@]} -eq 0 ] || run_batches train "${JOBS_T[@]}"
[ ${#JOBS_D[@]} -eq 0 ] || run_batches decode "${JOBS_D[@]}"

# ---- score every es_v4x_* run with test predictions (declared order first), plus the recipe's 3-seed ensemble
args=()
ref=runs/es_${TAG}_ens/episode_stage/predictions_test.parquet
[ -f "$ref" ] && args+=("ref_es_${TAG}_ens_3seed=$ref")
order=()
for spec in "${TRAIN[@]}" "${DECODE[@]}"; do order+=("$P${spec%%|*}"); done
for d in runs/$P*; do order+=("$(basename "$d")"); done      # earlier runs not in the lists above
seen=" "
for r in "${order[@]}"; do
  [[ "$seen" == *" $r "* ]] && continue
  seen+="$r "
  f=runs/$r/episode_stage/predictions_test.parquet
  [ -f "$f" ] && args+=("${r#$P}=$f")
done
score=($PY -m sarm_pipeline.labeler_score --gold $TEST_LABELS --done $DONE_TIMES --out $OUT/summary)
if [ -n "$DRY_RUN" ]; then show "${score[@]}" "${args[@]}"; [ ${#args[@]} -gt 0 ] || echo "    (+ NAME=runs/$P<variant>/episode_stage/predictions_test.parquet for each run)"; exit 0; fi
[ ${#args[@]} -gt 0 ] || { echo "[sweep] nothing to score"; exit 1; }
"${score[@]}" "${args[@]}"
echo SWEEP_LABELER_DONE
