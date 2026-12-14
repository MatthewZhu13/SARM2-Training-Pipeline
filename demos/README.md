# Demos

Test episodes 716, 777 and 899 of `lerobot/high_quality_folding` (never seen in training). Each video shows the
top camera with the model's stage and progress, and a timeline comparing the model's stages with LeRobot's own
`dense_subtask` labels.

The model is the final done-aware one (`scripts/train_final.sh`): once the fold is finished it switches to "done"
and progress holds at 1.0. On these episodes it detects done within 0.5–0.7 s of the stage labeler.

LeRobot's labels are mostly templates (`GOLD.md`), so "differs" against them is expected.

Re-render one: `scripts/render_episode.py --run <run> --episode <ep> --no-claude --out demos/<name>.mp4`
(needs `runs/<run>/{config.json,eval_test/predictions.parquet}` and the dataset video).
