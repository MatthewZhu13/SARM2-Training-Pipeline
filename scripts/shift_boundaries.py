"""Monkeypatch for the SARM2 stage estimator: pull each predicted stage boundary earlier by the model's typical lag.

The estimator only sees past frames, so it switches stage ~0.5 s after the whole-episode labeler does. For offline
use (labeling, demos) we shift each boundary k by the median lag for k. The lag is fit leave-one-episode-out, so the
accuracy reported is not fit on the episode it is scored on. Not usable online (it needs the future).

    .venv/bin/python scripts/shift_boundaries.py runs/final_end_s42/stage_only/predictions.parquet \
        --out runs/final_end_s42/stage_only/predictions_shifted.parquet
"""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("preds")
ap.add_argument("--out")
ap.add_argument("--fps", type=int, default=30)
args = ap.parse_args()

p = pd.read_parquet(args.preds).sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
K = int(max(p.stage_label.max(), p.stage_decoded.max()))
eps = {ep: d for ep, d in p.groupby("episode_index")}


def first(arr, k):
    i = np.flatnonzero(arr >= k)
    return int(i[0]) if len(i) else None


lag = {}                                              # lag[ep][k]: frames the model is late at boundary k
for ep, d in eps.items():
    a, b = d.stage_label.to_numpy(), d.stage_decoded.to_numpy()
    lag[ep] = {k: first(b, k) - first(a, k) for k in range(1, K + 1)
               if first(a, k) is not None and first(b, k) is not None}

out, rows = [], []
for ep, d in eps.items():
    b = d.stage_decoded.to_numpy()
    shift = {k: int(np.median([lag[o][k] for o in lag if o != ep and k in lag[o]] or [0])) for k in range(1, K + 1)}
    starts = [first(b, k) for k in range(1, K + 1)]
    new = np.zeros_like(b)
    prev = 0
    for k, s in zip(range(1, K + 1), starts):          # rebuild from shifted boundaries, keeping them in order
        if s is None:
            continue
        s = max(prev, min(len(b), s - shift[k]))
        new[s:] = k
        prev = s
    out.append(d.assign(stage_shifted=new))
q = pd.concat(out)
acc = lambda c: float((q[c] == q.stage_label).mean())
per_ep = q.groupby("episode_index").apply(lambda d: pd.Series({c: (d[c] == d.stage_label).mean()
                                                               for c in ("stage_decoded", "stage_shifted")}))
print(f"frame accuracy vs stage labeler ({q.episode_index.nunique()} test episodes)")
print(f"  model as is:          {acc('stage_decoded'):.3f}")
print(f"  boundaries shifted:   {acc('stage_shifted'):.3f}   (lag fit leave-one-episode-out)")
print(f"  episodes improved / worse: {(per_ep.stage_shifted > per_ep.stage_decoded).sum()} / "
      f"{(per_ep.stage_shifted < per_ep.stage_decoded).sum()}")
print("  median lag per boundary (s):", {k: round(np.median([l[k] for l in lag.values() if k in l]) / args.fps, 2)
                                         for k in range(1, K + 1)})
if args.out:
    q.to_parquet(args.out)
    print("wrote", args.out)
