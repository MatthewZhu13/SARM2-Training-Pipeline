"""Does predicted progress hold at 1.0 after the task is done? (test episodes with labels/done_times.json)

    .venv/bin/python scripts/eval_after_done.py runs/<run>/eval_test/predictions.parquet [...] [--done <done file>]

For frames after the labeled done time: mean progress, mean |1 - progress|, and how much progress still
rises over that tail (last value - value at done). Ideal: ~1.0, ~0, ~0.
"""
import argparse
import json

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("predictions", nargs="+")
ap.add_argument("--done", default="labels/done_times.json", help="e.g. labels/claude_done_v4.json")
args = ap.parse_args()
done = {int(k): v for k, v in json.load(open(args.done))["done_s"].items()}
for path in args.predictions:
    p = pd.read_parquet(path)
    vals, gaps, rises, before = [], [], [], []
    for ep, d in p.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        if ep not in done:
            continue
        t = d["frame_index"].to_numpy() / 30
        y = d["progress_pred"].to_numpy()
        after = t >= done[ep]
        if after.sum() < 15:
            continue
        ya = pd.Series(y[after]).rolling(15, min_periods=1).median().to_numpy()
        vals.append(ya.mean()); gaps.append(np.abs(1 - ya).mean()); rises.append(ya[-1] - ya[0])
        before.append(float(np.median(y[(t >= done[ep] - 1) & (t < done[ep])])) if (t < done[ep]).any() else np.nan)
    print(f"{path}\n  after done ({len(vals)} episodes): mean progress {np.mean(vals):.3f}, mean |1 - progress| {np.mean(gaps):.3f}, "
          f"still rising by {np.mean(rises):+.3f} over the tail; progress in the second before done {np.nanmean(before):.3f}")
