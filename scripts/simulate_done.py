"""SIMULATED preview of the done-aware model, for demos while final_end_s42 trains. Not a model output.

Starts from a real run's test predictions (default final_B_s42) and:
  * stage: frames from the stage labeler's done time on (labels/hand_ens_all_end.json, end of the last stage)
    become class 5 "done";
  * progress in the final fold: the model's own wiggle (prediction minus its 1 s moving average) is kept, but
    the trend is stretched so it rises from the value at the start of the final fold to 1.0 at the done time,
    with the wiggle fading out near done; from done on, progress is exactly 1.0.

    .venv/bin/python scripts/simulate_done.py --episodes 716 777 899 --out runs/sim_done/eval_test/predictions.parquet
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="final_B_s42")
ap.add_argument("--labels", default="labels/hand_ens_all_end.json")
ap.add_argument("--episodes", type=int, nargs="+", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

p = pd.read_parquet(Path("runs") / args.run / "eval_test" / "predictions.parquet")
labels = json.loads(Path(args.labels).read_text())
out = []
for ep in args.episodes:
    d = p[p.episode_index == ep].sort_values("frame_index").reset_index(drop=True)
    n = len(d)
    names, starts, ends = labels[str(ep)]
    done = int(ends[-1])                                   # labeler: final fold ends here
    stage = d.stage_decoded.to_numpy().copy()
    lab = d.stage_label.to_numpy().copy()
    prog = d.progress_pred.to_numpy().astype(float).copy()
    s4 = int(np.flatnonzero(stage == 4)[0]) if (stage == 4).any() else int(starts[-1])
    s4 = min(s4, done - 30)
    smooth = pd.Series(prog).rolling(30, center=True, min_periods=1).mean().to_numpy()
    wiggle = prog - smooth
    i = np.arange(s4, done)
    u = (i - s4) / max(done - s4, 1)                       # 0 -> 1 across the final fold
    p0 = smooth[s4]
    # the model's own trend shape over the final fold, stretched to end at 1.0 instead of trailing to the video end
    shape = (smooth[i] - p0) / max(smooth[min(done, n - 1)] - p0, 1e-3)
    shape = np.clip(np.maximum.accumulate(np.clip(shape, 0, None)), 0, 1)
    trend = p0 + (1 - p0) * shape / max(shape[-1], 1e-3)
    prog[i] = np.clip(trend + wiggle[i] * (1 - u) ** 0.5, 0, 1)
    prog[done:] = 1.0
    stage[done:] = 5
    lab[done:] = 5
    d = d.assign(stage_decoded=stage, stage_label=lab, progress_pred=prog)
    d.loc[d.index >= done, "progress_label"] = 1.0
    out.append(d)
    print(f"ep {ep}: final fold {s4 / 30:.1f}s -> done {done / 30:.1f}s (video {n / 30:.1f}s), "
          f"progress at final-fold start {p0:.2f}")
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
pd.concat(out).to_parquet(args.out)
print("wrote", args.out, "(SIMULATED)")
