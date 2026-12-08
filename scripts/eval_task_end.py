"""Score stage predictions including the task-done point (labels/test_gold_v3.json).

    .venv/bin/python scripts/eval_task_end.py runs/es_end_ens/episode_stage/predictions_test.parquet [more parquets]

Per run: frame stage accuracy vs v3 labels (stage 5 ends at done; after it = done/dummy), and the error of the
predicted done time (first frame of the final run of "outside every stage" after the last stage) vs the label.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sarm_pipeline.gold import corrected_labels  # noqa: E402

gold = json.load(open("labels/test_gold_v3.json"))
done = {int(k): v for k, v in json.load(open("labels/done_times.json"))["done_s"].items()}
for path in sys.argv[1:]:
    p = pd.read_parquet(path)
    k, dropped = corrected_labels(p, gold)
    acc = float((k["stage_decoded"] == k["gold"]).mean())
    errs = []
    for ep, d in k.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        if ep not in done:
            continue
        s = d["stage_decoded"].to_numpy()
        f = d["frame_index"].to_numpy()
        last5 = np.flatnonzero(s == 4)
        pred = (f[last5[-1]] + 1) / 30 if len(last5) else np.nan      # end of the final-fold run
        errs.append(pred - done[ep])
    e = np.array(errs)
    print(f"{path}\n  stage accuracy vs v3 (done-aware) labels: {acc:.3f}  ({k['episode_index'].nunique()} episodes)"
          f"\n  done-time error (s): median |err| {np.nanmedian(np.abs(e)):.1f}, mean signed {np.nanmean(e):+.1f}, "
          f"within 2 s {np.nanmean(np.abs(e) <= 2):.0%}, within 4 s {np.nanmean(np.abs(e) <= 4):.0%}")
