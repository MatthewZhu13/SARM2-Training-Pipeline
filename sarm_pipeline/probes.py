"""Edited-episode probes: does predicted progress respond correctly where the right answer is known?

Built from held-out test episodes, entirely from cached frames (no new video), then labeled with a trained
SARM2 run exactly as `eval` does:
  freeze    hold the frame at 40% of the episode for 20 s (a few frames of jitter), then continue.
            Right answer: progress stays flat during the hold.
  reverse   play to 60%, then play 60% -> 40% backwards, and stop. Right answer: progress drops by the
            label difference between those points.
  truncate  stop at 60%. Right answer: final progress = the label at 60%, not 1.
  splice    play to 60%, then jump back to 30% and continue to the end (a redo). Right answer: progress
            drops to the 30% level, then rises again.
Also, from the run's normal test predictions: progress MAE on smooth test episodes only (where linear
labels are roughly true) and flicker (1-s total variation of the prediction / that of the label; 1 = as
smooth as the label).

    python -m sarm_pipeline.probes --config configs/hqf_pilot.yaml --runs sarm_hand sarm_aug \
        [--smooth reports/smoothness/hqf/smooth_episodes.json] --out reports/probes/hqf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .dataset import Cache

FPS = 30
KINDS = {"freeze": 1, "reverse": 2, "truncate": 3, "splice": 4}


def edit_rows(length: int, kind: str, rng: np.random.Generator, fps: int = FPS) -> tuple[np.ndarray, np.ndarray, dict]:
    """(frame indices shown, frame whose label is the right answer, info) for one edit of an episode."""
    a, b, c = int(0.4 * length), int(0.6 * length), int(0.3 * length)
    f = np.arange(length)
    if kind == "freeze":
        hold = np.clip(a + rng.integers(-3, 4, 20 * fps), 0, length - 1)
        shown = np.r_[f[:a], hold, f[a:]]
        truth = np.r_[f[:a], np.full(len(hold), a), f[a:]]
        return shown, truth, {"hold": (a, a + len(hold))}
    if kind == "reverse":
        shown = np.r_[f[:b], f[a:b][::-1]]
        return shown, shown, {"peak": b - 1, "end": len(shown) - 1}
    if kind == "truncate":
        return f[:b], f[:b], {}
    if kind == "splice":
        shown = np.r_[f[:b], f[c:]]
        return shown, shown, {"jump": b}
    raise ValueError(kind)


def probe_cache(cache: Cache, episodes: list[int], seed: int = 0) -> tuple[Cache, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows, truth_rows, meta, ids, lengths = [], [], [], [], []
    for ep in episodes:
        r0, n = cache.row_start[ep], cache.length[ep]
        for kind, code in KINDS.items():
            shown, truth, info = edit_rows(n, kind, rng)
            pid = ep * 10 + code
            rows.append(r0 + shown)
            truth_rows.append(r0 + truth)
            ids.append(pid)
            lengths.append(len(shown))
            meta.append({"probe": pid, "episode": ep, "kind": kind, **{k: v for k, v in info.items()}})
    allr, allt = np.concatenate(rows), np.concatenate(truth_rows)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(int)
    pc = Cache(ids, dict(zip(ids, lengths)), dict(zip(ids, starts.tolist())),
               {cam: np.ascontiguousarray(cache.emb[cam][allr]) for cam in cache.cameras},
               cache.state[allr], cache.stage[allt], cache.progress[allt], cache.stage_names, cache.stage_emb,
               cache.task_emb, cache.state_mean, cache.state_std, cache.alpha, motion_scale=cache.motion_scale)
    # (window.motion_hz: motion is computed from this edited row order, clamped at each probe's own start)
    return pc, pd.DataFrame(meta).set_index("probe")


def _smooth(p: np.ndarray, rows_per_3s: int) -> np.ndarray:
    return pd.Series(p).rolling(max(rows_per_3s, 1), center=True, min_periods=1).median().to_numpy()


def probe_metrics(preds: pd.DataFrame, meta: pd.DataFrame, fps: int = FPS) -> pd.DataFrame:
    out = []
    for pid, d in preds.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        m = meta.loc[pid]
        f = d["frame_index"].to_numpy()
        step = int(np.median(np.diff(f))) if len(f) > 1 else 1      # prediction stride in frames
        w3 = max(1, (3 * fps) // step)                              # rows in 3 s
        p = _smooth(d["progress_pred"].to_numpy(), w3)
        lab = _smooth(d["progress_label"].to_numpy(), w3)          # same smoothing as the prediction
        at = lambda frame: min(int(np.searchsorted(f, frame)), len(f) - 1)
        r = {"probe": pid, "episode": int(m["episode"]), "kind": m["kind"]}
        if m["kind"] == "freeze":
            h0, h1 = m["hold"]
            r["pred_change"] = float(p[at(h1 - 1)] - p[at(h0)])     # right answer: 0
            r["right_answer"] = 0.0
            # how much the label rises over the same 20 s right after the hold (what a clock-based model would add)
            r["unfrozen_rise"] = float(lab[at(h1 + (h1 - h0))] - lab[at(h1)])
        elif m["kind"] == "reverse":
            r["pred_change"] = float(p[-1] - p[at(m["peak"])])
            r["right_answer"] = float(lab[-1] - lab[at(m["peak"])])
        elif m["kind"] == "truncate":
            r["pred_change"] = float(np.median(d["progress_pred"].to_numpy()[-w3:]))   # final value
            r["right_answer"] = float(np.median(d["progress_label"].to_numpy()[-w3:]))
        elif m["kind"] == "splice":
            j = at(m["jump"])
            r["pred_change"] = float(p[min(j + w3, len(p) - 1)] - p[max(j - w3, 0)])
            r["right_answer"] = float(lab[min(j + w3, len(lab) - 1)] - lab[max(j - w3, 0)])
        r["error"] = abs(r["pred_change"] - r["right_answer"])
        out.append(r)
    return pd.DataFrame(out)


def standard_metrics(pred_file: Path, smooth: set[int] | None, fps: int = FPS) -> dict:
    d = pd.read_parquet(pred_file).sort_values(["episode_index", "frame_index"])
    err = (d["progress_pred"] - d["progress_label"]).abs()
    flick = []
    for _, e in d.groupby("episode_index"):
        p, lab = e["progress_pred"].to_numpy()[::fps], e["progress_label"].to_numpy()[::fps]
        tv_lab = np.abs(np.diff(lab)).sum()
        if tv_lab > 0:
            flick.append(np.abs(np.diff(p)).sum() / tv_lab)
    res = {"mae_all": float(err.mean()), "flicker": float(np.median(flick))}
    if smooth:
        sel = d["episode_index"].isin(smooth)
        res["mae_smooth_eps"] = float(err[sel].mean())
        res["mae_rough_eps"] = float(err[~sel].mean())
        res["n_smooth_eps"] = int(d.loc[sel, "episode_index"].nunique())
    return res


def run(cfg_path: str, runs: list[str], out: str, smooth_file: str | None, stride: int, split: str = "test",
        overrides: list[str] | None = None, split_file: str | None = None) -> dict:
    from .evaluate import frame_predictions, load_models
    from .train import run_dir, setup
    results = {}
    smooth = None
    if smooth_file:
        listed = json.loads(Path(smooth_file).read_text())
        smooth = set(listed["episodes"] if isinstance(listed, dict) else listed)
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    for name in runs:
        ov = [f"eval.stride={stride}", *(overrides or [])]
        if split_file:
            ov.append(f"split.file={split_file}")
        cfg = load_config(Path("runs") / name / "config.json", ov)     # the run's own settings (window, labels)
        device, sp, cache = setup(cfg)
        pc, meta = probe_cache(cache, sp[split])
        preds = frame_predictions(cfg, pc, pc.episodes, load_models(cfg, cache, device), device)
        preds.to_parquet(o / f"probes_{name}.parquet")
        m = probe_metrics(preds, meta)
        m.to_csv(o / f"probes_{name}.csv", index=False)
        agg = dict(pred=("pred_change", "median"), right=("right_answer", "median"), error=("error", "median"))
        summ = m.groupby("kind").agg(**agg).round(3).to_dict(orient="index")
        if "unfrozen_rise" in m:
            summ["freeze"]["unfrozen_rise"] = round(float(m["unfrozen_rise"].median()), 3)
        std_file = run_dir(cfg) / f"eval_{split}" / "predictions.parquet"
        results[name] = {"probes": summ, "standard": standard_metrics(std_file, smooth) if std_file.exists() else None}
        print(name, json.dumps(results[name], indent=1))
    (o / "summary.json").write_text(json.dumps(results, indent=1))
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smooth")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--split-file")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    run(args.config, args.runs, args.out, args.smooth, args.stride, overrides=args.set, split_file=args.split_file)


if __name__ == "__main__":
    main()
