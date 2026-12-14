# Handoff (updated 2026-12-14)

Where the SARM2 labeling work stands, for the next session.

## `final_end_s42` (done-aware folding model): finished 2026-12-07, not yet written up
- Trained on the GPU box (`~/SARM-Data-Labeling`). The first run stopped silently at step 15,900/30,000 and was resumed with `--resume`.
- Validation stopped improving by ~5k steps; 8–10k steps would give the same model.
- Test split (45 episodes), vs `final_B_s42` (no done class):

  | | `final_end_s42` | `final_B_s42` |
  |---|---|---|
  | stage, fine-tuned, ordered decoding | 86.9% (90.7% excl. ±1 s) | 89.5% (92.9%) |
  | stage estimator alone, ordered | 88.1% (92.3%) | 89.3% (93.0%) |
  | progress MAE / Spearman | 0.0286 / 0.988 | 0.0284 / 0.988 |
  | boundary error, median | 0.6 s | 0.5 s |

  `final_end_s42` has a sixth class ("done"), so its stage accuracy is over a harder label set.
- On demo episodes 716/777/899 it detects done within 0.5–0.7 s of the labeler and holds progress at ≥0.97 afterwards (`reports/demo/ep*_done_model.mp4`, local only).
- Still to do: pull the after-done check (`scripts/eval_after_done.py`), `reports/probes/end` and `reports/separation_end` (AUROC) from the box and add everything to `docs/RESULTS.md`.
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
1. Write up `final_end_s42` (above) in `docs/RESULTS.md` + README.
2. **VLM labeling (#4):**
   - The local Qwen2.5-VL-7B failed: evenly spaced times, per-frame answers always "C".
   - Proposed: the Anthropic API (`claude-opus-5-5`) on public data only. Pilot on the 40 test episodes (~$2–5), compare with the Claude labels, then ~150 seed episodes → retrain the labeler. Use the Batch API for scale.
   - Needs an API key or `ant auth login`.
   - `DeplaceAI/video2workflow`'s handoff records the Claude API as approved for Deplace (Oct 28 sync with Parth). Confirm with Parth that this covers SARM and client frames.
3. **Box packaging (new task):** item into a cardboard box, then close the flaps.
   - Dataset: ETHRC's `yams-carton-box-closing-*` session repos (public, Apache-2.0; ~299 episodes over 7 sessions, ~30 s each; top-down + two wrist cameras, 30 fps). No stage labels. The base repo `ETHRC/yams-carton-box-closing` is empty (0 episodes in its metadata); `-combined` merges two sessions. `noe-exploring` looks like exploration (7–99 s episodes): check before using.
   - Draft stages (from episode 0): pick item → place in box → first side flap → second side flap → front/back flaps → done.
   - Preview clips: `scripts/cut_hf_episodes.py <repo> --n 8 --extra left_wrist right_wrist --out reports/box_preview/<session>`.
   - Only labeled alternative: gated `RoboCOIN/AgiBot-g1_box_storage_cardboard_box_*` (has `subtask_annotations.jsonl`; whether the box gets closed is unchecked). Others checked and rejected: Unitree Fold_The_Paper_Box (no items), bimanual_box_packing (no closing), BoxED (no video).
   - `DeplaceAI/video2workflow` has a packaging prompt and LLM judge worth reusing for the VLM labels.
   - About 3 days.
4. **Client data (#6):** paused until the LeRobot model is stable. Client data stays on the box; nothing goes to outside APIs without sign-off. Policy sign-off (Parth) is still pending.
5. **Small change offered:** `scripts/box.sh sync` uses rsync `--delete` and has removed box-only label files twice. Exclude `labels/` from the delete.

## Box rules
- The box costs money while on and auto-stops after 30 min idle.
- Long jobs run in their own tmux session (killing a shared session killed its child runs).
- Start the box with the start script; it retries while no GPU is free in us-west3-b.
- The SSH key has a passphrase: run `ssh-add` before Claude can connect.
