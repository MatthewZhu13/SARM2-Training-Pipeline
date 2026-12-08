"""When is the task done? End the last stage there, so progress holds at 1.0 afterwards.

Stage labels ran the final stage to the end of the video, so progress kept rising while the robot retracted,
moved the finished square or waited. "Done" = the first second from which the scene keeps looking like the
episode's end state: the top-camera embedding (cached SigLIP vector, one per second) stays within `thr` cosine
distance of the mean of the last 2 s, allowing short dips (a few seconds) for moving the folded shirt.
It must fall inside the labeled last stage; otherwise the episode keeps its labels.

    python -m sarm_pipeline.task_end --config configs/hqf_pilot.yaml --labels labels/hand_ens_all.json \
        --out labels/hand_ens_all_end.json [--sheets reports/task_end --n-sheets 12]

Frames after the new end are outside every stage: the `dummy` class with progress 1.0 (labels.episode_labels).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config

FPS = 30


def done_second(top: np.ndarray, thr: float, max_dip_s: int = 4, min_hold_s: int = 2) -> int | None:
    """First second t such that from t to the end, the scene stays close to the end state
    (cosine distance <= thr), except for dips of at most max_dip_s seconds."""
    e = np.asarray(top[::FPS], dtype=np.float32)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    end = e[-min_hold_s:].mean(0)
    end /= np.linalg.norm(end)
    dist = 1.0 - e @ end
    close = dist <= thr
    t, dip = len(close), 0
    for i in range(len(close) - 1, -1, -1):          # walk back from the end while it stays (mostly) close
        if close[i]:
            t, dip = i, 0
        else:
            dip += 1
            if dip > max_dip_s:
                break
    return t if t < len(close) - min_hold_s else None


def apply(cfg_path: str, labels_path: str, out: str, thr: float, min_stage_s: float = 2.0,
          margin_s: float = 0.5) -> pd.DataFrame:
    cfg = load_config(cfg_path, [])
    names = list(cfg.stages.names)
    d = Path(cfg.cache_dir)
    index = pd.read_parquet(d / "index.parquet").set_index("episode_index")
    top = np.load(d / "emb_top.npy", mmap_mode="r")
    labels = json.loads(Path(labels_path).read_text())
    rows, new = [], {}
    for key, seg in labels.items():
        if key.startswith("_"):
            new[key] = seg
            continue
        ep = int(key)
        seg_names, starts, ends = [list(x) for x in seg]
        if ep not in index.index or not seg_names:
            new[key] = seg
            continue
        r0, n = int(index.loc[ep, "row_start"]), int(index.loc[ep, "length"])
        t = done_second(top[r0:r0 + n], thr)
        last_start = starts[-1]
        status = "kept"
        if t is not None:
            end_frame = min(int((t + margin_s) * FPS), n)
            if end_frame - last_start >= min_stage_s * FPS and end_frame < ends[-1]:
                ends[-1] = end_frame
                status = "ended"
            else:
                status = "too_early"                  # done time not inside the last stage: keep the labels
        new[key] = [seg_names, starts, ends]
        rows.append({"episode": ep, "length_s": n / FPS, "done_s": t, "last_stage_start_s": last_start / FPS,
                     "tail_s": (n - ends[-1]) / FPS, "status": status})
    new["_task_end"] = {"made_by": "sarm_pipeline.task_end", "source_labels": labels_path, "threshold": thr,
                        "margin_s": margin_s, "rule": "last stage ends where the scene starts matching the end state"}
    Path(out).write_text(json.dumps(new))
    t = pd.DataFrame(rows).set_index("episode")
    print(t["status"].value_counts().to_dict(), "| tail after done (s): median %.1f, 75%% %.1f, 90%% %.1f" %
          tuple(np.percentile(t["tail_s"], [50, 75, 90])))
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.05, help="cosine distance to the end state that counts as done")
    ap.add_argument("--table", help="write the per-episode table here (csv)")
    args = ap.parse_args()
    t = apply(args.config, args.labels, args.out, args.thr)
    if args.table:
        t.to_csv(args.table)


if __name__ == "__main__":
    main()
