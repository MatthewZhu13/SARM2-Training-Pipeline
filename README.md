# SARM-Data-Labeling

A pipeline that takes a LeRobot v3.0 dataset, trains SARM2 (a stage estimator and a reward model) on it, and labels every frame (or selected frames) with a learned stage and a progress value.

SARM2's model code comes from [`xdofai/opensarm`](https://github.com/xdofai/opensarm), pinned as a submodule. Data loading, labels, the training loop and evaluation are ours.

## Setup
```bash
git submodule update --init          # fetches third_party/opensarm
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q tests
```
Use Python 3.10 or newer. On a machine that already has CUDA PyTorch, create the venv with `--system-site-packages`.

## Final folding model (`lerobot/high_quality_folding`)
Two scripts reproduce it on the GPU box:

| Script | What it does | Time |
|---|---|---|
| `scripts/label_stages.sh` | Trains the whole-episode stage labeler (3 seeds) on 40 Claude-labeled seed episodes with a task-done point (`labels/hand_train_end.json`), and writes stage labels for every episode (`labels/hand_ens_all_end.json`) | ~15 min |
| `scripts/train_final.sh [run] [baseline]` | Smoothness flags → SARM2 (stage estimator + reward model) → test evaluation, after-done check, probes, accepted vs rejected | ~1 h |

Final settings: done-aware stage labels (after the fold is done: class `dummy`, progress 1.0), episodes missing a
stage excluded, progress trained on smooth episodes plus mildly flagged ones, stall + splice augmentation from a
seeded manifest, 1 MoE expert, seed 42. Results: [`RESULTS.md`](RESULTS.md).

### The same recipe on new Claude API labels (v4)
The Claude API labels (`label-claude`, a stage starts on the gripper's first touch) use a different boundary
convention, so training and evaluation both switch to them; nothing from the old label files is used. With
`LABEL_TAG` unset both scripts run exactly as above.
```bash
# laptop or box: split labels/vlm/claude_v4.json into seed (train/val), test reference and done times
.venv/bin/python scripts/claude_to_recipe.py labels/vlm/claude_v4.json --tag v4
#   -> labels/claude_seed_v4.json, labels/claude_test_v4.json, labels/claude_done_v4.json
# box (after box.sh sync):
LABEL_TAG=v4 scripts/label_stages.sh   # runs es_v4_s0..2, es_v4_ens; labels/pseudo_v4.json, labels/hand_ens_all_v4.json
LABEL_TAG=v4 scripts/train_final.sh    # run final_v4_s42; labels/{smooth,progress_train}_hqf_v4.json,
                                       # reports/smoothness/hqf_v4, reports/probes/final_v4_s42, reports/separation_final_v4_s42
```
Only episodes with status ok / repaired are used. A test episode without a usable label is left out of every score
(`_exclude_episodes`), rather than falling back to the dataset's labels. A skipped stage stays skipped: seed episodes
keep it out of their segments (SARM2 then leaves them out of training, like any episode missing a stage), and test
episodes give it zero length, so they stay in the evaluation. Details: the docstring of `scripts/claude_to_recipe.py`.

**Not started** (tag `v5ns`, files made; not trained yet): with `--not-started` the first stage starts at Claude's
first touch (`_times.start_s`) instead of frame 0, in the seed and test files. Frames before it are outside every
stage: the same dummy class as after done, with progress 0. The stage labeler learns dummy there. The ordered
decoder's pre-start state keeps the two dummy periods apart, and the labeler's output segments start at the decoded
first touch. Stage accuracy (labeler and SARM2) counts those frames as dummy in both the labels and the predictions.
`metrics.json` gets `progress.before_start` (SARM2's predicted progress there; the label is 0). The labeler score
adds `start_first_med_s` (first-touch error).
```bash
.venv/bin/python scripts/claude_to_recipe.py labels/vlm/claude_v4.json --tag v5ns --not-started
LABEL_TAG=v5ns scripts/label_stages.sh && LABEL_TAG=v5ns scripts/train_final.sh   # box; run final_v5ns_s42
```

**Merging label runs** (prompt v5 adds a done-note rule): `scripts/merge_claude_labels.py` merges label-claude
outputs (no episode may be labeled in two of them) into one file that `claude_to_recipe.py` reads as usual.
`--done-note-fix` applies prompt v5's rule to an older (v4) input from Claude's saved notes: Done moves up to 3
frames earlier to an unhedged "square" note, unless a refold or a hedged note follows (on claude_v4.json: 541, 625,
867, 955, 968, 1-2 s each). Every move is listed in `_done_note_fix`.
```bash
.venv/bin/python scripts/merge_claude_labels.py labels/vlm/claude_v4.json labels/vlm/claude_v5_new60.json \
    --out labels/vlm/claude_v5.json --done-note-fix labels/vlm/claude_v4.json
.venv/bin/python scripts/claude_to_recipe.py labels/vlm/claude_v5.json --tag v5 [--not-started]
```

**Holds** (tag `v5h` = v5 + not started + holds; files made, not trained): inside a stage, progress used to rise
linearly in time, so adjusting / pressing / rotating after a fold counted as progress. With `--hold` the seed and test
files get `_hold` ({episode: [[start, end) frames]}): stretches inside a fold stage (never the slide) where Claude's
per-second notes (`labels/vlm/claude_v5.frames.parquet`) are clearly not folding, at least 2 notes in a row
(`sarm_pipeline/hold.py`; unclear notes count as folding). Stage-aware progress is flat there and rises over the
stage's active frames only (a stage with no active frame stays linear). The stage labeler gets a hold head (BCE,
`episode_stage.hold_weight`, default 0.5) only when the seed file has `_hold`; its predictions add `p_hold`, and
`pseudo.py` writes `_hold` for every episode (p_hold > 0.5 for >= 2 s inside a decoded fold stage; seed and test
episodes keep Claude's). `eval_task_end.py` adds hold accuracy / F1 vs Claude's test holds
(`<predictions>_hold.json`); SARM2's `metrics.json` adds `progress.rise_in_hold` (target 0) and
`progress.at_last_active` (final fold, target ~1). Without `_hold` / `--hold` everything is as before.
```bash
.venv/bin/python scripts/claude_to_recipe.py labels/vlm/claude_v5.json --tag v5h --not-started --hold
LABEL_TAG=v5h scripts/label_stages.sh && LABEL_TAG=v5h scripts/train_final.sh   # box; run final_v5h_s42
```

**v6** (tag `v6` = v5h + finishing stage + hold-weighted labeler + share-matched hold cutoff; config
`configs/hqf_v6.yaml`, files made, not trained). Two changes:
- *Finishing stage* `Finish: adjust the folded t-shirt` after the final fold. The final fold now ends at the last
  lay-over (end of the last Claude note in it naming an explicit folding / laying action, `claude_to_recipe.is_layover`:
  fold, refold, lay / laid, lift, flip, tuck; state-only notes like "square forming" do not count), finishing runs to
  done (Claude's final outline, unchanged) when that is >= 1 s, else the episode has none (51/94 seed, 21/42 test
  episodes have one, median 2 s; optional stage: never
  "incomplete" in smoothness, not `skipped`/unclear in the test file). It gets a fixed 0.03 of the bar
  (`labels.fixed_shares`; the other stages share 0.97 by time), so progress is ~0.97 at the last lay-over. It is no
  fold stage (no holds). `_last_fold_s` (seed/test) and `last_fold_s` (done file) keep the lay-over time next to done.
  The stage list has its own text embeddings, `cache/.../text_v6.pt` (`stages.text_file`; the scripts run
  `python -m sarm_pipeline text --config configs/hqf_v6.yaml` first; old names keep text.pt's vectors).
- *Pause marks*: the labeler's hold BCE weights hold frames x4 (`episode_stage.hold_pos_weight`, default 1; ~3.8 =
  active/held fold frames in the v6 seed), and `pseudo.py` picks the p_hold cutoff so the held share of fold time on
  the ensemble-labeled train/val episodes matches Claude's on the seed episodes (`episode_stage.hold_share: auto`,
  or `--hold-share`; recorded in `_hold_meta`, default 0.5 as before). `eval_task_end.py --hold-cutoff` scores at it.
SARM2 for v6 trains the reward model 20k steps (in `hqf_v6.yaml`). `metrics.json` adds `finishing` (progress at the
last lay-over, finishing-start timing). `CFG` / `LABELER_SET` are new env vars of both scripts (default = as before).
```bash
.venv/bin/python scripts/claude_to_recipe.py labels/vlm/claude_v5.json --tag v6 --config configs/hqf_v6.yaml \
    --not-started --hold --finishing
# box: weighted labeler (x4, from the config) and an unweighted one on the same files, then the 4 pause-mark combos
LABEL_TAG=v6 CFG=configs/hqf_v6.yaml scripts/label_stages.sh
LABEL_TAG=v6pw1 CFG=configs/hqf_v6.yaml SEED_LABELS=labels/claude_seed_v6.json TEST_LABELS=labels/claude_test_v6.json \
  DONE_TIMES=labels/claude_done_v6.json LABELER_SET="episode_stage.hold_pos_weight=1" scripts/label_stages.sh
.venv/bin/python scripts/score_holds.py --config configs/hqf_v6.yaml --seed labels/claude_seed_v6.json \
  --test labels/claude_test_v6.json unweighted=v6pw1 weighted=v6 --out reports/holds_v6/summary
LABEL_TAG=v6 CFG=configs/hqf_v6.yaml scripts/train_final.sh final_v6_s42
LABEL_TAG=v6 CFG=configs/hqf_v6.yaml EXTRA_SET="train.seed=43 window.augment_seed=43" scripts/train_final.sh final_v6_s43
```
`scripts/sweep_labeler.sh`, `sarm_pipeline/labeler_score.py` and `scripts/posthoc_fixes.py` still assume the five-stage
list (v4/v5 analysis tools).

Screening stage-labeler variants on the v4 labels (box, after `LABEL_TAG=v4 scripts/label_stages.sh`; ~1 h):
```bash
scripts/sweep_labeler.sh                    # all variants; or name some: scripts/sweep_labeler.sh base sub5 ens3_done1
DRY_RUN=1 scripts/sweep_labeler.sh          # print the commands only
# -> runs es_v4x_<variant> (1 seed each, 4 at a time), reports/sweep_labeler_v4/summary.{csv,md}
```
Each variant is a `--set` override of `episode-stage` (class weights, boundary loss weight, subsample 5, camera /
time / state-change inputs, self-training on confident ensemble labels, label smoothing) or a re-decode of the test
set with a per-stage decoding bias (from `es_v4x_base` or the recipe's 3-seed ensemble). The options are listed in
the docstring of `sarm_pipeline/episode_stage.py`; all are off by default. The summary has one row per variant:
stage accuracy (every frame, excluding ±1 s of a change), done-time error and third/final-fold start error vs
`labels/claude_{test,done}_v4.json` (`python -m sarm_pipeline.labeler_score`). It refuses to overwrite a run.

## Run
One command runs every step:
```bash
python -m sarm_pipeline all --config configs/hqf_pilot.yaml
```
You can also run the steps one at a time:

| Step | What it does | Output |
|---|---|---|
| `prep` | Downloads metadata and splits the stage-labeled episodes 80/10/10 by episode, with a fixed seed | `splits/*.json` |
| `fetch` | Downloads only the data parquets and videos holding those episodes | `data/<dataset>/` |
| `embed` | Decodes every video once and caches a frozen SigLIP-2 vector per frame and camera, plus state and stage boundaries | `cache/<dataset>/` |
| `train-stage` | Trains the stage estimator (cross-entropy on the anchor frame's stage) | `runs/<run>/stage/{best,latest}.pt`, `metrics.jsonl` |
| `train-reward` | Trains the reward model; it loads the stage estimator and fine-tunes it jointly | `runs/<run>/reward/...` |
| `eval` | Labels every test frame the way the labeler will, then computes metrics and plots | `runs/<run>/eval_test/` |

To change any setting without editing files, pass `--set key=value`, for example `--set labels.progress=linear train.val_every=500`. To continue an interrupted training run, add `--resume`.

Configs:
- `configs/hqf_pilot.yaml`: the full run on `lerobot/high_quality_folding` (451 stage-labeled episodes)
- `configs/sep_full_folding.yaml`: accepted vs rejected episodes from `lerobot/full_folding` (evaluation only)
- `configs/smoke.yaml`: 6 episodes, about 60 steps per model, an end-to-end check that takes minutes
- `configs/box_v1.yaml` / `configs/box_bad_noe.yaml`: the box-packing sessions ("Box packing" below)

### On the GPU box
```bash
scripts/box.sh start && scripts/box.sh sync && scripts/box.sh setup
scripts/box.sh run configs/hqf_pilot.yaml        # runs in tmux on the box
scripts/box.sh log configs/hqf_pilot.yaml        # follow it; keeps the box awake during CPU-only steps
scripts/box.sh pull configs/hqf_pilot.yaml       # bring back metrics, plots, checkpoints
scripts/box.sh stop                              # the box costs money while on
```

## How it works

### Data
- `v3.py` reads v3.0 metadata. It maps every (episode, frame, camera) to (mp4 file, frame inside that file) and to the frame's row in the data parquet. Nothing is converted to v2.1.
- `embed.py` decodes each mp4 front to back once. Each frame is resized to 224×224 and encoded with frozen SigLIP-2 (`google/siglip2-base-patch16-224`), and the vectors are stored as float16. After that, training never touches video.
- `labels.py` turns stage boundaries into per-frame labels:
  - **stage**: one of the 5 folding stages, or `dummy` outside them
  - **progress**: `linear` (frame / length) or `stage_aware`, where progress = (share of the earlier stages) + (this stage's share × position within the stage). The stage shares come from the train split.

### Training windows
`dataset.py` builds windows. With `n_obs_steps: 6` and `frame_gap: 30` (opensarm's defaults):
- **reward model**: episode start frame + 5 history frames 1 s apart + anchor = 7 frames × 3 cameras, plus 16-dim joint state
- **stage estimator**: 5 history frames + anchor = 6 frames
- **rewind**: in reward-model training only, about 80% of samples get 1–3 recent frames appended in reverse order, with their lower progress, so the model learns that undoing work lowers progress. Validation and evaluation never rewind.
- **stall / splice** (`window.stall_prob`, `window.splice_prob`; 0.15 each in `scripts/train_final.sh`): stall freezes the last k slots on one moment with flat progress; splice swaps only the anchor for a frame 5–30 s earlier, with its lower progress. At most one of stall / splice / jump / undo / rewind per sample.
- **regression: jump / undo** (opt-in, off by default; `window.jump_prob`, `window.undo_prob`, `window.jump_s` default [5, 30] s): at labeling time a regression fills the last few history slots as well as the anchor, which splice and rewind never show, so the model trusted the history and dropped only part way (stress test, 43–93% of the right drop). **jump**: the last k slots (k = 1..6, ending at the anchor) show the same 1 s-spaced stretch shifted d s earlier (d in `jump_s`, clamped at the episode start; skipped if the anchor would cross it). **undo**: the last k slots (k = 2..6) show the episode played backwards at 1 s per slot from the last un-edited history slot (skipped if that crosses the episode start); with `motion_hz` on, their motion is the reversed clip's own past, `state[f + j*step] - state[f]`. Every slot's target is the progress (the anchor's stage) of the frame shown. Manifest kind codes 4 jump, 5 undo; the manifest settings only list them when on, so older runs' manifests are reused unchanged. First experiment: `LABEL_TAG=v6nf CFG=configs/hqf_v6nf.yaml TEST_LABELS=labels/claude_test_v5h.json DONE_TIMES=labels/claude_done_v5h.json EXTRA_SET="window.jump_prob=0.15 window.undo_prob=0.15" scripts/train_final.sh final_v6nf_reg_s42` (with stall 0.15 / splice 0.15 that leaves 40% for rewind / none), then `scripts/augment_episode.py --run final_v6nf_reg_s42 --episode 690 958 899`.
- **fine joint motion** (opt-in, off by default): `window.motion_hz` (0 = off) and `window.motion_s` (default 1.0) add, per slot, the joint state deltas `state[f - j*step] - state[f]` for j = 1..K (step = round(fps / motion_hz) frames, K = round(motion_s × motion_hz), clamped at the episode start), each divided by its RMS over the train episodes (`label_stats.json` `motion_scale`); stall slots and padding get zeros. 10 Hz, 1 s on the 16-dim state = 160 extra inputs to both models. E.g. `LABEL_TAG=v6nf CFG=configs/hqf_v6nf.yaml TEST_LABELS=labels/claude_test_v5h.json DONE_TIMES=labels/claude_done_v5h.json EXTRA_SET="window.motion_hz=10" scripts/train_final.sh final_v6nf_mot_s42`; eval, probes, separation and `scripts/augment_episode.py` read it from the run's saved config.

### Models and training
- `sarm2.py`:
  - imports opensarm's `ActionTransformer` (stage estimator) and `RewardTransformer` (MoE reward model) unchanged
  - contains the loss code copied from opensarm's workspaces
- `train.py`:
  - runs for a fixed step budget, with AdamW, warmup + cosine decay and gradient clipping
  - validates every `val_every` steps on a fixed set of windows; `best.pt` is the checkpoint with the lowest validation loss
- `evaluate.py` reports, per frame on held-out episodes:
  - stage accuracy, confusion matrix and boundary error, for the stage estimator alone and as fine-tuned
  - progress MAE and Spearman correlation, and how often progress drops on good demos
  - an oracle-stage ablation (progress error when the reward model is given the true stage)
  - `stage_decoded` is ordered (forward-only) decoding; opt-in `eval.decode_back_penalty` (default null = off) lets it step back to an earlier stage (failures / undone work) at that cost, in stride-1 (30 fps) units, divided by `eval.stride` when decoding (recommended 320 = 64 per decoded frame at stride 5; `scripts/decode_back_eval.py` re-decodes saved predictions offline, `reports/decode_back/summary.md`). With it on, done / finishing timing metrics that assume a forward-only path (`finishing_metrics`, `eval_task_end.py`'s done, `augment_episode.py`'s called_done) keep their definitions and can shift. The stage labeler's decoding is unchanged.

## Stage labels: what's wrong with the dataset's and how we fix them
The dataset's `dense_subtask` stage labels are mostly templates (60 episodes share exactly the same
boundaries) and sit a median 3–5 s early against the video. Models trained on them top out around
75–81%. 40 Claude-labeled train/val episodes fix that (Claude = a VLM viewing frames; no human labels, see
`GOLD.md`): a whole-episode labeler (our offline helper, not SARM2) trained on them alone scores 94.7% on blind
Claude labels of the test set, and SARM2 trained on its output 92.9% (frames within ±1 s of a stage boundary not
counted; 91.4% and 89.5% counting every frame, see `RESULTS.md`). See `GOLD.md`.

Label files (`labels/`):

| File | What it is |
|---|---|
| `hand_train_end.json` | 40 Claude-labeled train/val episodes (seed labels), with the task-done point |
| `done_times.json` | Claude's task-done time for every test episode |
| `test_gold_v3.json` | Blind Claude stage labels for all 45 test episodes, ending at the done time (evaluation only) |
| `hand_ens_all_end.json` | Final labels: labeler ensemble on train/val, seed labels where they exist, test labels for evaluation |

| Command | What it does |
|---|---|
| `episode-stage --set labels.segments_override=labels/hand_train_end.json episode_stage.only_override_episodes=true` | Train the whole-episode stage labeler (bidirectional GRU over cached embeddings + ordered decoding) on the seed labels |
| `python -m sarm_pipeline.pseudo --config <cfg> --runs <labeler runs>` | Ensemble labeler runs into an override label file |
| `python -m sarm_pipeline.gold <predictions.parquet>` | Score predictions against the blind test labels |
| `python -m sarm_pipeline.task_end` | Find the task-done point from the top-camera embeddings |
| `python -m sarm_pipeline.smoothness` | Flag rough episodes (pauses, idle, re-grasps, odd stage lengths, labeler disagreement) |
| `python -m sarm_pipeline.vlm_label label-claude --prompt prompts/hqf_folding_claude.yaml --episodes <list> --out <json>` | Stage labels from the Claude API (public `lerobot/` datasets only; `pip install -e ".[vlm]"`, key in `.env`): one request per episode (episodes over 250 frames: interleaved chunks that each span the whole episode), every top-camera frame at 1 fps, one stage name per frame (not started, the stages, done), ordered decoding. `--max-usd` caps spend (checked against each call's worst case); re-running with the same `--out` resumes and keeps paid labels (`--overwrite` starts fresh); `--dry-run` writes the requests and frames to `reports/vlm/<name>/dryrun` without calling the API |
| `python -m sarm_pipeline.vlm_label score-claude --labels <json> --out reports/vlm/<name>` | Agreement of those labels with the earlier Claude labels (every frame, and leaving out ±0.5 s / ±1 s around a stage change), stage-change and done-time errors, plus `review.html` for checking by eye |
| `python -m sarm_pipeline.review` | Build a page for a person to check the labels |
| `--set labels.segments_override=<file>` | Use a label file everywhere, including SARM2 training |

## Box packing (`ETHRC/yams-carton-box-closing-*`, step 1: code and files, not trained)
A two-arm bi_yams robot puts a fan into an open cardboard box, folds in the two side flaps, swings the lid over and
tucks its front tab in (25-40 s per episode). Public LeRobot v3.0 data, one Hugging Face repo per recording session,
read as one dataset: `dataset.sessions` in `configs/box_v1.yaml` (`v3.MultiV3Dataset`; global episode id =
`id_offset` + the session's episode_index, so label files, caches and splits keep integer keys). Single-repo configs
behave as before.

| session | id_offset | episodes | use |
|---|---|---|---|
| 19-04-2026 | 0 | 14 | train/test |
| fri-tom-mat | 1000 | 8 | train/test |
| mon-tom-mat | 2000 | 52 | not used (no license on its card) |
| noe-exploring | 3000 | 22 | bad/odd examples only (`configs/box_bad_noe.yaml`) |
| sat-michael-mat | 4000 | 133 | train/test (4012, 3 s, dropped by `dataset.min_length_s: 10`) |
| tue-tom-mat-2 | 5000 | 20 | train/test (5019, 3 s, dropped) |
| wed-tom-elias | 6000 | 50 | train/test |

- Stages (`stages.names`): Put the fan in the box, Fold in the side flaps, Close the lid; plus Not started (before
  the first touch of the fan, progress 0) and Done (box closed, progress 1), as in the folding v5h/v6nf recipe
  (`claude_to_recipe.py --not-started --hold`). Holds (flat progress while waiting / adjusting / reaching) in every
  work stage: `stages.hold_stages` (default without it: stage names containing "fold", the folding rule). The last
  hold stage is the "final" stage of the done / hold metrics. Other settings as `configs/hqf_v6nf.yaml`.
- Cameras: top = `observation.images.topdown`, left / right = the wrist cameras; 14-dim state, grippers at 6 and 13.
- Claude prompt `prompts/box_claude.yaml` (folding v5 rules: a stage starts on first contact that begins its
  motion, adjusting / redoing stays in the stage, a note saying "box closed" means Done; the notes use the words
  `hold.py` reads). Its `cameras: [top, left, right]` sends each 1-fps frame as the top view with both wrist views
  tiled under it (640x720, `vlm_label.tile_frames`); `cameras: [top]` sends the top view alone. Estimated (from the
  folding runs' measured usage, Opus 5.5, ~31 frames per box episode, no API call made): top only ~480 input
  tokens per frame, ~17k per episode, ~$0.10/episode; tiled ~690 per frame, ~24k per episode, ~$0.13/episode
  (~$1.3 for the 10-episode pilot, ~$11 for all 90). The code's own `--dry-run` estimate is higher ($0.26-0.36 per
  episode) because it guesses more output than the folding runs produced.
- Episodes for Claude: `scripts/box_episode_list.py` -> `labels/box_claude_episodes.json` (pilot 10 = 1 seed + 1 test
  per session; seed 50 and test 40 spread over the sessions, at least 2 of each per session; the other 133 are left
  to the stage labeler) and `splits/box_v1.json` (test = the 40 Claude test episodes; val = 10 seed + 13 others).
- Corrupted video: `scripts/check_frames.py` -> `reports/box_frames/summary.md` (git-ignored; see LOG.md).

```bash
# laptop: data for the labeler (public; ~0.7 GB), then the pilot and the rest (resumes the same --out)
.venv/bin/python -m sarm_pipeline fetch --config configs/box_v1.yaml
.venv/bin/python -m sarm_pipeline.vlm_label label-claude --config configs/box_v1.yaml --prompt prompts/box_claude.yaml \
    --episodes <pilot from labels/box_claude_episodes.json> --out labels/vlm/box_claude_v1.json --max-usd 2.5
.venv/bin/python -m sarm_pipeline.vlm_label label-claude ... --episodes <claude_episodes> --out labels/vlm/box_claude_v1.json --max-usd 15
.venv/bin/python scripts/claude_to_recipe.py labels/vlm/box_claude_v1.json --config configs/box_v1.yaml --tag box_v1 --not-started --hold
# GPU box (sessions under data/ethrc_box/<name>; else --set dataset.session_roots.<name>=<dir>)
python -m sarm_pipeline fetch --config configs/box_v1.yaml && python -m sarm_pipeline embed --config configs/box_v1.yaml
LABEL_TAG=box_v1 CFG=configs/box_v1.yaml scripts/label_stages.sh
python -m sarm_pipeline.separation select --config configs/box_bad_noe.yaml && python -m sarm_pipeline.separation embed --config configs/box_bad_noe.yaml
LABEL_TAG=box_v1 CFG=configs/box_v1.yaml SEP_CFG=configs/box_bad_noe.yaml scripts/train_final.sh final_box_v1_s42
```
The stage labeler's steps load a cache whose non-seed episodes have no labels yet (`Cache.unlabeled`: dummy stage,
progress 0); SARM2 `train-stage` / `train-reward` / `eval` refuse such episodes. `labeler_score --config` names its
start columns from `stages.short_names`; `render_episode.py` labels the bars with them. Folding-only analysis scripts
(`posthoc_fixes.py`, `augment_episode.py`, `decode_back_eval.py`, `pause_signal_test.py`, `sweep_labeler.sh`,
`vlm_label score-claude`) are unchanged and not needed for the box recipe.

## Demos
Videos of the model on held-out episodes are in [`demos/`](demos/).

## Previewing a dataset
`scripts/cut_hf_episodes.py <repo> --n 8 --extra left_wrist right_wrist --out <dir>` cuts episodes of a public
LeRobot v3 dataset into MP4s (main camera plus small extra views). `scripts/render_episode.py --run <run> --episode <ep>
--out <mp4>` renders an episode with the model's stage and progress.

## Painpoints
- The progress score is a learned estimate, not ground truth. Training labels rise steadily within each stage, so the model only learns stall and regression behavior from rewind augmentation and from reading the scene. That has to be checked on real failure episodes.
- Settings are capped for a 40GB GPU (`train.gpu_mem_fraction`). The SigLIP pass runs only once, in `embed`.

## Areas for improvement
- **When stages start.** Most stage errors sit at the change from one stage to the next, especially into "slide"
  (72% right) and "third fold" (82%). The model only sees the past, so it switches about 0.5 s after the labels do,
  and the labels themselves are only accurate to about 1 s (one Claude labeler, one frame per second, no person
  checked). A human-checked set of boundaries would show how much of the remaining error is real.
- **When the last stage ends.** The training labels ran the final fold to the end of the video, so progress kept
  rising while the arms retracted. The done-aware version adds a "done" stage (detected within 0.6 s), but costs about
  2 points of stage accuracy and hasn't been scored on good vs bad demos yet.
