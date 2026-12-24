"""Stress test: an edited test episode with pauses, a regression, a redo and a failure that never finishes, labeled by a
trained SARM2 run exactly as `eval` does, scored against the right answer (and optionally rendered as a video).

    .venv/bin/python scripts/augment_episode.py --run final_v6nf_s42 --episode 690 958 899 --render
    -> reports/augment/<run>/{predictions.parquet, timeline.parquet, segments.json, metrics.json, ep<N>.mp4}

The edited timeline is made from the episode's own cached frames (like sarm_pipeline/probes.py), from its label stage
boundaries in the run's cache (the run's labels.segments_override; Claude's labels for test episodes). Plan "stress":
  1  play from the start to the middle of the 2nd fold
  2  frozen pause: one frame held 6 s, a few frames of jitter
  3  play on to the end of the 2nd fold, with
  4  a real-motion pause spliced in where it happens: a Claude-marked hold (--holds `_hold`, >= 2 s, after the frozen
     frame, in the 2nd fold if possible, else the 3rd) of at most 3 s, played forward, backward, forward (6-9 s of arm
     motion, no fold progress); without one, the last 2.5 s of the 2nd fold
  5  play the 3rd fold
  6  regression: the 3rd fold backwards (the fold comes undone) to the end of the 2nd fold
  7  redo: the 3rd fold forward again, then the final fold up to its middle
  8  failure: jump back to the middle of the 2nd fold, play 5 s and stop (never reaches done)
Right answer for every shown frame = the run's label (stage, progress) of that frame; frozen frames keep the frozen
frame's label (probes' truth rows). So progress is flat in both pauses (in the 2nd: flat with hold-aware labels, a
small up-down-up with plain stage-aware labels), drops in the regression and at the failure jump, ends well below 1.
stage_decoded uses the run's eval decoding (forward only); `--set eval.decode_back_penalty=<x>` lets it step back to an
earlier stage (sarm_pipeline/decode.py; offline re-decode of saved predictions: scripts/decode_back_eval.py).

Outputs (one row per predicted frame, eval's stride; frame_index = edited time):
  predictions.parquet  eval's columns + source_frame (original frame shown), truth_frame, segment (plan step name)
  timeline.parquet     every edited frame: source_frame, truth_frame, segment, stage_label, progress_label
  segments.json        {episode: [{index, name, kind, start_s, end_s, ...}]} in edited-timeline seconds
  metrics.json         per episode and the run's medians (see plan_metrics)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sarm_pipeline.hold import fold_stage_names  # noqa: E402

FPS = 30
FREEZE_S = 6.0          # frozen pause length
JITTER = 3              # +-frames of jitter around the frozen frame
PAUSE_MIN_S = 2.0       # shortest Claude hold used for the real-motion pause
PAUSE_MAX_S = 3.0       # at most this much of the hold is ping-ponged (3 passes: 6-9 s)
FALLBACK_S = 2.5        # without a hold: the last 2.5 s of the 2nd fold
FAIL_S = 5.0            # played after the failure jump
EDGE_S = 1.0            # metrics: start / end value of a segment = median prediction over its first / last second
NOTE = "EDITED: pauses, regression, failure (no finish)"


def plan_stage_ids(stage_names: list[str]) -> dict[str, int]:
    """Indices of the 2nd, 3rd and final fold among the run's stages (fold stages in order; hold.fold_stage_names)."""
    real = [n for n in stage_names if n != "dummy"]
    folds = fold_stage_names(real)
    if len(folds) < 4:
        raise ValueError(f"plan stress needs four fold stages, got {folds}")
    return {"second": real.index(folds[1]), "third": real.index(folds[2]), "final": real.index(folds[-1])}


def stage_span(stage: np.ndarray, k: int) -> tuple[int, int]:
    """[first frame, last frame + 1) of stage k in one episode's per-frame labels."""
    idx = np.flatnonzero(np.asarray(stage) == k)
    if not len(idx):
        raise ValueError(f"stage {k} is not in this episode's labels")
    return int(idx[0]), int(idx[-1]) + 1


def pause_window(holds, mid2: int, e2: int, e3: int, fps: int = FPS) -> tuple[int, int, str]:
    """(start, length, source) of the real-motion pause window: a Claude hold of >= PAUSE_MIN_S inside (mid2, e3),
    the one in the 2nd fold closest to its end first, else the 3rd fold's earliest; at most PAUSE_MAX_S of it. Without
    one, the last FALLBACK_S of the 2nd fold."""
    lo, min_len, max_len = mid2 + 1, int(round(PAUSE_MIN_S * fps)), int(round(PAUSE_MAX_S * fps))
    cands = []
    for a, b in holds or []:
        a, b = max(int(a), lo), min(int(b), e3)
        for x, y in ((a, min(b, e2)), (max(a, e2), b)):        # never across the 2nd / 3rd fold boundary
            if y - x >= min_len:
                cands.append((0, e2 - y, x, y) if y <= e2 else (1, x - e2, x, y))
    if cands:
        _, _, a, b = min(cands)
        return a, min(b - a, max_len), "claude_hold"
    a = max(lo, e2 - int(round(FALLBACK_S * fps)))
    return a, e2 - a, "fallback_end_of_2nd_fold"


def ping_pong(a: int, n: int) -> np.ndarray:
    """Frames a .. a+n-1 forward, back to a, forward again (no frame repeated at the turns); ends on a+n-1."""
    f = np.arange(a, a + n)
    return np.r_[f, f[:-1][::-1], f[1:]]


def build_plan(stage: np.ndarray, holds, ids: dict[str, int], rng: np.random.Generator,
               fps: int = FPS) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Plan "stress" for one episode. stage: (length,) per-frame stage labels; holds: [[start, end), ...] frames;
    ids: plan_stage_ids. Returns (shown source frames, truth source frames, segments) where segments are dicts with
    name, kind, start / end (edited frames, end exclusive) and plan details."""
    s2, e2 = stage_span(stage, ids["second"])
    s3, e3 = stage_span(stage, ids["third"])
    s4, e4 = stage_span(stage, ids["final"])
    if e2 - s2 < 4 or e3 - s3 < 2 or e4 - s4 < 2 or not (e2 <= s3 and e3 <= s4):
        raise ValueError(f"stages too short or out of order: 2nd {s2}-{e2}, 3rd {s3}-{e3}, final {s4}-{e4}")
    mid2, mid4 = (s2 + e2) // 2, (s4 + e4) // 2
    a, n, source = pause_window(holds, mid2, e2, e3, fps)
    shown, truth, segs = [], [], []

    def add(name: str, kind: str, frames: np.ndarray, truth_frames: np.ndarray | None = None, **info):
        frames = np.asarray(frames, dtype=np.int64)
        if not len(frames):
            return
        start = sum(len(x) for x in shown)
        shown.append(frames)
        truth.append(frames if truth_frames is None else np.asarray(truth_frames, dtype=np.int64))
        segs.append({"index": len(segs) + 1, "name": name, "kind": kind, "start": start, "end": start + len(frames),
                     "src_first": int(frames[0]), "src_last": int(frames[-1]), **info})

    def play(lo: int, hi: int):         # continuous play, named by the fold it is in
        for x, y in ((lo, min(hi, e2)), (max(lo, e2), hi)):
            if y > x:
                name = f"play {'2nd' if y <= e2 else '3rd'} fold"
                add(name + (" (after the pause)" if any(sg["name"] == name for sg in segs) else ""), "play",
                    np.arange(x, y))

    add("play to the middle of the 2nd fold", "play", np.arange(0, mid2))
    frozen = np.clip(mid2 + rng.integers(-JITTER, JITTER + 1, int(round(FREEZE_S * fps))), 0, len(stage) - 1)
    add("frozen pause (one frame held)", "frozen_pause", frozen, np.full(len(frozen), mid2), frozen_frame=mid2)
    play(mid2, a)
    add("real-motion pause (hold ping-pong)", "motion_pause", ping_pong(a, n), source=source, window=[a, a + n])
    play(a + n, e3)
    add("regression: 3rd fold backwards", "regression", np.arange(s3, e3 - 1)[::-1])
    add("redo: 3rd fold again", "redo", np.arange(s3 + 1, e3))
    add("play final fold to its middle", "play", np.arange(e3, mid4))
    fail_end = min(mid2 + int(round(FAIL_S * fps)), mid4)
    add("failure: back to mid 2nd fold, play, stop", "failure", np.arange(mid2, fail_end))
    for sg in segs:
        sg["start_s"], sg["end_s"] = round(sg["start"] / fps, 2), round(sg["end"] / fps, 2)
        sg["src_first_s"], sg["src_last_s"] = round(sg["src_first"] / fps, 2), round(sg["src_last"] / fps, 2)
    return np.concatenate(shown), np.concatenate(truth), segs


def segment_column(segs: list[dict], length: int) -> np.ndarray:
    out = np.empty(length, dtype=object)
    for sg in segs:
        out[sg["start"]:sg["end"]] = sg["name"]
    return out


def plan_metrics(d: pd.DataFrame, segs: list[dict], dummy: int, fps: int = FPS) -> dict:
    """Model vs right answer on one edited episode. d: its predictions (frame_index = edited frame). Rises / drops
    are end - start of a segment, each the median over that segment's first / last EDGE_S (within the segment)."""
    d = d.sort_values("frame_index")
    f = d["frame_index"].to_numpy()
    p, lab = d["progress_pred"].to_numpy(), d["progress_label"].to_numpy()
    w = int(round(EDGE_S * fps))

    def edge(sg: dict, which: str, arr: np.ndarray) -> float:
        inside = (f >= sg["start"]) & (f < sg["end"])
        sel = inside & ((f < sg["start"] + w) if which == "start" else (f >= sg["end"] - w))
        if not sel.any():                                   # segment shorter than the stride
            sel = inside if inside.any() else np.arange(len(f)) == int(np.argmin(np.abs(f - sg["start"])))
        return float(np.median(arr[sel]))

    def change(sg_a: dict, which_a: str, sg_b: dict, which_b: str) -> dict:
        pr = edge(sg_b, which_b, p) - edge(sg_a, which_a, p)
        ri = edge(sg_b, which_b, lab) - edge(sg_a, which_a, lab)
        return {"pred": round(pr, 4), "right": round(ri, 4), "error": round(pr - ri, 4)}

    by_kind = {sg["kind"]: sg for sg in segs}
    out = {"seconds": round(segs[-1]["end"] / fps, 1)}
    for kind in ("frozen_pause", "motion_pause", "regression"):
        sg = by_kind[kind]
        out[kind] = change(sg, "start", sg, "end")
        inside = (f >= sg["start"]) & (f < sg["end"])
        if kind != "regression" and inside.any():      # largest excursion above the pause's start value
            out[kind]["pred_max_rise"] = round(float(p[inside].max() - edge(sg, "start", p)), 4)
    out["motion_pause"]["source"] = by_kind["motion_pause"]["source"]
    fail = by_kind["failure"]
    out["failure_jump"] = change(segs[fail["index"] - 2], "end", fail, "start")
    out["final_progress"] = {k: round(edge(fail, "end", a), 4) for k, a in (("pred", p), ("right", lab))}
    out["final_progress"]["error"] = round(out["final_progress"]["pred"] - out["final_progress"]["right"], 4)
    out["progress_mae"] = round(float(np.abs(p - lab).mean()), 4)
    sl = d["stage_label"].to_numpy()
    out["stage_accuracy"] = {"decoded": round(float((d["stage_decoded"].to_numpy() == sl).mean()), 4),
                             "per_frame": round(float((d["stage_pred"].to_numpy() == sl).mean()), 4)}
    out["max_progress"] = {"pred": round(float(p.max()), 4), "right": round(float(lab.max()), 4)}
    out["stays_below_1"] = bool(p.max() < 1.0)
    started = np.maximum.accumulate(sl != dummy)                    # after the labeled first touch
    dec, per = d["stage_decoded"].to_numpy(), d["stage_pred"].to_numpy()
    stride = float(np.median(np.diff(f))) if len(f) > 1 else 1.0
    out["called_done"] = {"decoded": bool(((dec == dummy) & np.maximum.accumulate(dec != dummy)).any()),
                          # seconds the per-frame argmax says done after the labeled first touch
                          "per_frame_s": round(float(((per == dummy) & started).sum()) * stride / fps, 1)}
    out["per_segment_mae"] = {sg["name"]: round(float(np.abs(p - lab)[(f >= sg["start"]) & (f < sg["end"])].mean()), 4)
                              for sg in segs if ((f >= sg["start"]) & (f < sg["end"])).any()}
    return out


def summarize(per_ep: dict) -> dict:
    """Medians over episodes of the headline numbers."""
    med = lambda xs: round(float(np.median(xs)), 4)      # noqa: E731
    m = list(per_ep.values())
    out = {}
    for k in ("frozen_pause", "motion_pause", "regression", "failure_jump", "final_progress"):
        out[k] = {x: med([e[k][x] for e in m]) for x in ("pred", "right", "error")}
    out["progress_mae"] = med([e["progress_mae"] for e in m])
    out["stage_accuracy"] = {x: med([e["stage_accuracy"][x] for e in m]) for x in ("decoded", "per_frame")}
    out["max_progress_pred"] = med([e["max_progress"]["pred"] for e in m])
    out["episodes_below_1"] = sum(e["stays_below_1"] for e in m)
    out["episodes_done_decoded"] = sum(e["called_done"]["decoded"] for e in m)
    out["episodes"] = len(m)
    return out


def print_table(run: str, per_ep: dict) -> None:
    print(f"\n{run}: change in progress, model / right answer (start -> end of the segment; pauses: right = 0 or ~0)")
    cols = ["ep", "freeze", "motion pause", "regression", "fail jump", "final", "MAE", "stage dec/frame", "max", "done"]
    print("  ".join(f"{c:>13}" for c in cols))
    for ep, e in per_ep.items():
        pair = lambda k: f"{e[k]['pred']:+.2f}/{e[k]['right']:+.2f}"     # noqa: E731
        vals = [str(ep), pair("frozen_pause"), pair("motion_pause"), pair("regression"), pair("failure_jump"),
                f"{e['final_progress']['pred']:.2f}/{e['final_progress']['right']:.2f}", f"{e['progress_mae']:.3f}",
                f"{e['stage_accuracy']['decoded']:.2f}/{e['stage_accuracy']['per_frame']:.2f}",
                f"{e['max_progress']['pred']:.2f}", "yes" if e["called_done"]["decoded"] else "no"]
        print("  ".join(f"{v:>13}" for v in vals))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="final_v6nf_s42")
    ap.add_argument("--runs-dir", default="runs", help="where <run>/config.json lives")
    ap.add_argument("--episode", type=int, nargs="+", required=True)
    ap.add_argument("--out", help="default reports/augment/<run>")
    ap.add_argument("--holds", default="labels/claude_test_v5h.json",
                    help="label file whose `_hold` gives Claude's pause intervals (same for every run)")
    ap.add_argument("--seed", type=int, default=0, help="jitter of the frozen pause (rng seeded with seed + episode)")
    ap.add_argument("--render", action="store_true", help="also write ep<N>.mp4 with scripts/render_episode.py")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. train.device=cpu")
    args = ap.parse_args()

    from sarm_pipeline.config import load_config
    from sarm_pipeline.dataset import Cache
    from sarm_pipeline.evaluate import frame_predictions, load_models
    from sarm_pipeline.train import setup

    cfg = load_config(Path(args.runs_dir) / args.run / "config.json", args.set)    # the run's own settings
    device, sp, cache = setup(cfg, write=False)
    out = Path(args.out or Path("reports/augment") / args.run)
    out.mkdir(parents=True, exist_ok=True)
    holds = json.loads(Path(args.holds).read_text()).get("_hold", {}) if args.holds else {}
    ids = plan_stage_ids(cache.stage_names)
    dummy = len(cache.stage_names) - 1

    rows, truth_rows, lengths, plans, eps = [], [], [], {}, []
    for ep in args.episode:
        if ep not in cache.length:
            raise SystemExit(f"episode {ep} is not in {cfg.cache_dir}")
        if ep not in sp["test"]:
            print(f"warning: episode {ep} is not in {args.run}'s test split", file=sys.stderr)
        r0, n = cache.row_start[ep], cache.length[ep]
        shown, truth, segs = build_plan(cache.stage[r0:r0 + n], holds.get(str(ep), []), ids,
                                        np.random.default_rng(args.seed + ep))
        rows.append(r0 + shown)
        truth_rows.append(r0 + truth)
        lengths.append(len(shown))
        plans[ep] = (shown, truth, segs)
        eps.append(ep)
    allr, allt = np.concatenate(rows), np.concatenate(truth_rows)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(int)
    # same construction as probes.probe_cache: shown rows give pictures / state, truth rows the labels
    pc = Cache(eps, dict(zip(eps, lengths)), dict(zip(eps, starts.tolist())),
               {cam: np.ascontiguousarray(cache.emb[cam][allr]) for cam in cache.cameras},
               cache.state[allr], cache.stage[allt], cache.progress[allt], cache.stage_names, cache.stage_emb,
               cache.task_emb, cache.state_mean, cache.state_std, cache.alpha,
               None if cache.hold is None else cache.hold[allt], motion_scale=cache.motion_scale)
    # window.motion_hz: motion comes from the edited sequence's own previous frames (a frozen pause gives ~0)
    preds = frame_predictions(cfg, pc, eps, load_models(cfg, cache, device), device)

    timeline, seg_json, per_ep = [], {}, {}
    for ep, st in zip(eps, starts):
        shown, truth, segs = plans[ep]
        seg_col = segment_column(segs, len(shown))
        timeline.append(pd.DataFrame({
            "episode_index": ep, "frame_index": np.arange(len(shown)), "source_frame": shown, "truth_frame": truth,
            "segment": seg_col, "stage_label": pc.stage[st:st + len(shown)],
            "progress_label": pc.progress[st:st + len(shown)]}))
        sel = preds["episode_index"] == ep
        fi = preds.loc[sel, "frame_index"].to_numpy()
        preds.loc[sel, "source_frame"] = shown[fi]
        preds.loc[sel, "truth_frame"] = truth[fi]
        preds.loc[sel, "segment"] = seg_col[fi]
        seg_json[str(ep)] = segs
        per_ep[ep] = plan_metrics(preds[sel], segs, dummy)
    preds["source_frame"] = preds["source_frame"].astype(np.int64)
    preds["truth_frame"] = preds["truth_frame"].astype(np.int64)
    preds.to_parquet(out / "predictions.parquet")
    pd.concat(timeline, ignore_index=True).to_parquet(out / "timeline.parquet")
    seg_json["_meta"] = {"run": args.run, "plan": "stress", "fps": FPS, "holds_file": args.holds, "seed": args.seed,
                         "stage_ids": ids, "times": "start_s / end_s: edited timeline; src_*: original episode"}
    (out / "segments.json").write_text(json.dumps(seg_json, indent=1))
    metrics = {"run": args.run, "summary": summarize(per_ep), "episodes": {str(k): v for k, v in per_ep.items()}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print_table(args.run, per_ep)
    print(json.dumps(metrics["summary"], indent=1))

    if args.render:
        for ep in eps:
            cmd = [sys.executable, str(ROOT / "scripts/render_episode.py"), "--run", args.run, "--runs-dir",
                   args.runs_dir, "--episode", str(ep), "--preds", str(out / "predictions.parquet"),
                   "--timeline", str(out / "timeline.parquet"), "--note", NOTE, "--out", str(out / f"ep{ep}.mp4")]
            subprocess.run(cmd, check=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
