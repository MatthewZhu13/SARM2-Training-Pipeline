# SARM-Data-Labeling

A pipeline that takes a LeRobot v3.0 dataset, trains SARM2 (a stage estimator and a reward model) on it, and labels every frame (or selected frames) with a learned stage and a progress value.

SARM2's model code comes from [`xdofai/opensarm`](https://github.com/xdofai/opensarm), pinned as a submodule. Data loading, labels, the training loop and evaluation are ours.

## Setup
```bash
git clone --recurse-submodules git@github.com:DeplaceAI/SARM-Data-Labeling.git
cd SARM-Data-Labeling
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
| `python -m sarm_pipeline.vlm_label` | Stage labels from a local VLM (Qwen2.5-VL-7B; did not work well enough: boundary times came out evenly spaced) |
| `python -m sarm_pipeline.review` | Build a page for a person to check the labels |
| `--set labels.segments_override=<file>` | Use a label file everywhere, including SARM2 training |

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
