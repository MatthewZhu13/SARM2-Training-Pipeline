# Results

SARM2 on `lerobot/high_quality_folding` (robot folding a T-shirt). For every frame of a video it predicts:
- **stage**: which of the 5 folding steps is happening (first fold, slide, second fold, third fold, final fold)
- **progress**: how far through the task the robot is, from 0 to 1

All numbers are on **45 test episodes the model never trained on** (`splits/hqf_v1.json`). The main model is
`final_B_s42`.


## Headline
| Question | Result |
|---|---|
| Does it get the stage right? | **92.9%** of frames within ±1 s of a stage change (89.5% counting every frame) |
| Is progress accurate? | Off by **0.028** on average (on a 0–1 scale) |
| Does progress rise in the right order? | Spearman **0.988** (1.0 = perfect) |
| Can it tell good demos from bad ones? | AUROC **0.94** vs **0.70** for the public HF model |

**Why "within ±1 s".** The labels come from one frame per second, so a stage change is only known to about a second.
We leave out frames within 1 s of each labeled change; a prediction half a second off there isn't a real mistake.

## 1. Stages and progress
| | Our SARM2 (`final_B_s42`) | HF baseline (`folding_sarm_reward`) |
|---|---|---|
| Stage accuracy, within ±1 s | **92.9%** | no stages |
| Stage accuracy, every frame | **89.5%** | no stages |
| Progress error (MAE) | **0.028** | 0.066 |
| Progress order (Spearman) | **0.988** | 0.969 |
| Median stage-change timing error | 0.5 s | |

## 2. Telling good demos from bad ones

`high_quality_folding` is a hand-picked subset of `lerobot/full_folding`. We compare:
- **good:** the 45 test episodes (picked by the HF team)
- **bad:** 90 episodes from the same recording sessions that were *not* picked

Each episode's progress curve becomes one score, and AUROC is the chance that a random good episode scores better
than a random bad one (0.5 = coin flip, 1.0 = perfect):

| Score | Our SARM2 | HF baseline |
|---|---|---|
| `backward`: how much progress goes down | **0.94** | 0.70 |
| `final`: progress at the end | **0.90** | 0.55 |

**Checks:**
- **Not just length.** Bad episodes run a little longer, but length alone scores only 0.59.
- **Not the camera or session.** Against only the bad episodes recorded in the same sessions as good ones, an earlier
  SARM2 run still scored 0.94.
- **Caveat:** on bad episodes the progress curve sometimes flickers to near 0 for a frame. That still separates the two
  groups, but `backward` partly means "looks unfamiliar", not only "went backwards". Smooth the curve before using it
  to find *where* an episode goes wrong.

## 3. Follow-up: knowing when the fold is done

In the training labels, the last stage ran to the end of the video, so progress kept rising while the arms
retracted. The done-aware version (`scripts/train_final.sh`, demos in [`demos/`](demos/)) adds a "done" stage:

| | Before (`final_B_s42`) | Done-aware |
|---|---|---|
| Stage accuracy, within ±1 s (every frame) | 92.9% (89.5%) | 90.7% (86.9%), with "done" as a 6th class |
| Progress error | 0.028 | 0.029 |
| When it says "done" | +5.8 s late (no done stage) | 0.6 s median error |
| Good vs bad AUROC | 0.94 / 0.90 | not measured yet |
