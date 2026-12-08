# Handoff (2026-12-07)

Where the SARM2 labeling work stands, for the next session. Nothing since commit 46af249 is committed yet (see `git status`).

## Running right now
- GPU box (`ssh deplace-gpu`, repo `~/SARM-Data-Labeling`), tmux session `end_resume`: finishes `final_end_s42` (the folding model trained with task-done labels).
- The first run stopped at step 15,900/30,000 at 17:12 with no error. It was resumed with `--resume` through `~/end_resume.sh` (a copy of `scripts/end_retrain.sh` without the smoothness and stage steps).
- When `END_RETRAIN_DONE` appears in `logs/end_resume.log`, look at:
  - `runs/final_end_s42/eval_test/` (stage, progress MAE)
  - output of `scripts/eval_after_done.py` / `eval_task_end.py`: does progress hold at 1.0 after the fold is done? (vs `final_B_s42`)
  - `reports/probes/end`, `reports/separation_end` (AUROC vs `final_B_s42`)
- Then render: `scripts/render_episode.py --run final_end_s42 --episode 541 --no-claude` (copy `runs/final_end_s42/{config.json,eval_test/predictions.parquet}` to the laptop first). Progress should flatten at ~67 s.
- `logs/smooth_end.log` on the box was overwritten by mistake. The label files it produced are intact.

## Final folding recipe (`lerobot/high_quality_folding`)
- **Labels:** stage labels from `labels/hand_ens_all_end.json`, made by the whole-episode BiGRU labeler ensemble (`es_end_ens`), trained on Claude-labeled episodes. Done-aware: after the fold is done → class "done", progress 1.0.
- **Split exclusion:** episodes without all 5 stages (`labels/smooth_hqf_end.json` → `incomplete`).
- **Progress training set:** smooth episodes plus borderline ones with one allowed flag (`labels/progress_train_hqf_end.json`).
- **Model settings:**
  - stall + splice augmentation (0.15 each) from a fixed seeded manifest
  - 1 MoE expert (10 experts ≈ 1; the router collapses with the entropy bonus)
  - seed 42
- **Before the done fix, `final_B_s42`:** stage 89.5% (92.9% with ±1 s tolerance), progress MAE 0.028, AUROC final 0.895 / backward 0.938 (HF baseline 0.553 / 0.699).
- **Done fix:** the new labeler gets done time within 2 s on 95% of test episodes. The new stage estimator gets 90.8% stage accuracy, done median error 0.6 s (old: +5.8 s).
- **Weak stages:** slide (72%), third fold (80%).

## Caveats
- All stage labels trace back to Claude viewing contact sheets, with no human check. The review page `reports/review/index.html` is ready for a human pass.
- LeRobot's own labels agree with the Claude labels on only 62.9% of frames (`reports/compare/index.html`).
- A config change mid-run affected sa1e_s44, sam_s43, sam_s44 (design runs only).

## Open tasks
1. Finish/report `final_end_s42` (above). Update `docs/RESULTS.md` + README with the final config and numbers. Commit.
2. **VLM labeling (#4):**
   - The local Qwen2.5-VL-7B failed: evenly spaced times, per-frame answers always "C".
   - Proposed: the Anthropic API (`claude-opus-5-5`) on public data only. Pilot on the 40 test episodes (~$2–5), compare with the Claude labels, then ~150 seed episodes → retrain the labeler. Use the Batch API for scale.
   - Needs an API key or `ant auth login`.
3. **Box packaging (new task):** items into a box, then fold the box closed.
   - Draft stages: pick/place items → side flaps → long flaps/lid → tuck/secure → done.
   - Candidate datasets to inspect (cameras, flaps actually folded, any success flags): `unitreerobotics/G1_Dex1_PackPhone`, `RoboCOIN/AgiBot-g1_box_storage_cardboard_box_a/_c`, and the gated `RoboCOIN/*food_packaging`.
   - BoxED (VR human demos, no video) is not usable for SARM2.
   - About 3 days once a dataset is chosen.
4. **Client data (#6):** paused until the LeRobot model is stable. Client data stays on the box; nothing goes to outside APIs without sign-off. Policy sign-off (Parth) is still pending.
5. **Small change offered:** `scripts/box.sh sync` uses rsync `--delete` and has removed box-only label files twice. Exclude `labels/` from the delete.

## Box rules
- The box costs money while on and auto-stops after 30 min idle.
- Long jobs run in their own tmux session (killing a shared session killed its child runs).
- Start the box with the start script; it retries while no GPU is free in us-west3-b.
- The SSH key has a passphrase: run `ssh-add` before Claude can connect.
