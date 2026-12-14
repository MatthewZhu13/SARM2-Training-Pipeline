# Stage labels: how they were made

The dataset comes with stage labels, but they are mostly copy-pasted templates (60 episodes share exactly the same
times) and sit 3–5 s early compared with the video. So we made our own.

**Who labeled.** Claude looked at sheets of top-camera frames, one per
second, with only the timestamp printed (no dataset labels, no model predictions), and wrote down when each stage
starts.

## The rule
A stage starts on the first frame where the previous stage's result is in place. Idle time and reaching for the next
grasp belong to the next stage. If a step is redone, the redo stays in that step.

| Stage | Starts when |
|---|---|
| 1 First fold (both arms) | the episode starts |
| 2 Slide the shirt closer | the first fold is down (fold line visible) |
| 3 Second fold (both arms) | the shirt is pulled up against the robot edge |
| 4 Third fold (one arm) | the shirt is a long strip |
| 5 Final fold (one arm) | the strip is folded in half |
| Done | the shirt is a finished square and no more folding follows (arms retract, move it, or wait) |

The rule matches episode 566, one of the few with hand-made dataset labels: its times are 12, 16, 25, 38 s, and
labeling it blind with this rule gives 13, 16, 24, 37 s.

## The files

| File | What's in it |
|---|---|
| `labels/hand_train_end.json` | 40 train/val episodes (seed labels the stage labeler learns from) |
| `labels/test_gold_v3.json` | all 45 test episodes (used only for scoring) |
| `labels/done_times.json` | when each of these episodes is done |
| `labels/hand_ens_all_end.json` | every episode: the stage labeler's output, plus the two files above where they exist |

- 50 train/val episodes were drawn at random; 10 were skipped as `unclear`, almost all from one off-angle camera with a
  grey shirt where the fold can't be read. 5 of the 45 test episodes are `unclear` too and aren't scored.
- File names say `hand` for historical reasons; the labels are Claude's.

## How consistent are they?
- **Claude vs itself:** 23 test episodes labeled twice agreed with a median difference of 0 s; on average they were
  0.7–2.2 s apart depending on the stage change. The start of the final fold is the least repeatable (65% within 2 s).
- **Dataset labels vs Claude:** the dataset's are a median 3–5 s early at every stage change.
- One labeler made both the training and test labels, so models learn its reading of the rule. A second labeler (or a
  person) on a subset would show how much of the score is that convention.

## What they're worth
Stage accuracy of the whole-episode stage labeler on the test episodes, depending on what it was trained on:

| Trained on | Accuracy (every frame) | Within ±1 s |
|---|---|---|
| The dataset's own labels | 75.5% | |
| Dataset labels, with bad episodes relabeled automatically | 81.1% | 84.6% |
| **40 Claude-labeled episodes only** | **91.4%** | **94.7%** |
| The above + its own labels on all 406 train/val episodes | 91.3% | 94.7% |

40 carefully labeled episodes beat 400 template-labeled ones. Adding more self-made labels didn't help: the same few
hard episodes stay wrong.

With the done point added, the stage labeler puts it within 2 s of Claude's on 95% of test episodes.

Score any predictions against the test labels: `python -m sarm_pipeline.gold runs/<run>/episode_stage/predictions_test.parquet`
(`scripts/eval_task_end.py` also scores the done time).
