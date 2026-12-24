"""Which episodes are smooth? Label-free per-episode checks, for choosing progress-training episodes.

Progress labels rise linearly through each stage, which is only roughly true on episodes without stalls,
retries or re-grasps. This scores every episode on independent signals and marks it smooth only if it
passes all of them:

  stage_ratio      longest stage / that stage's median duration          (a stage that dragged on)
  idle_s           longest stretch with an almost unchanged top camera, from the first stage's start (not the
                   Not-started frames before it, if the labels have them) to the last stage
  pause_s          longest stretch with almost no joint motion, same window
  grip_excess      gripper close events beyond the median for each stage, summed (re-grasps)
  disagree_s       largest boundary difference between two stage sources, if a second one is given
  length_pct       episode length percentile within the set
  missing_stages   the stage labels do not contain every stage (failed demo, or a view where the labeler could
                   not see a stage). Always excluded: status "incomplete", regardless of the other checks.
                   The finishing stage (config stages.finishing, configs/hqf_v6.yaml) is optional: an episode
                   without one is not incomplete.

Thresholds are percentiles of the set itself (default: flag above the 90th), so the same code works on
any dataset. smooth = no flags, borderline = 1 flag, rough = 2+.

    python -m sarm_pipeline.smoothness --config configs/hqf_pilot.yaml \
        --stages labels/hand_ens_all_end.json [--compare <predictions.parquet or labels.json>] --out reports/smoothness/hqf

Stage sources: a segments file (labels/*.json) or a predictions parquet with `stage_decoded`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config

FPS = 30


def load_stage_starts(path: str, n_stages: int, names: list[str] | None = None) -> dict[int, dict[int, float]]:
    """{episode: {stage k: start frame}} from a segments json or a predictions parquet (stage_decoded)."""
    out: dict[int, dict[int, float]] = {}
    if path.endswith(".parquet"):
        df = pd.read_parquet(path).sort_values(["episode_index", "frame_index"])
        for ep, d in df.groupby("episode_index"):
            s, f = d["stage_decoded"].to_numpy(), d["frame_index"].to_numpy()
            out[int(ep)] = {int(k): float(f[s == k][0]) for k in range(n_stages) if (s == k).any()}
        return out
    for key, seg in json.loads(Path(path).read_text()).items():
        if key.startswith("_"):
            continue
        seg_names, starts, ends = seg
        idx = [names.index(n) for n in seg_names] if names else list(range(len(seg_names)))
        out[int(key)] = {k: float(s) for k, s in zip(idx, starts)}
        out[int(key)][n_stages] = float(ends[-1]) if ends else np.nan          # end of the last stage
    return out


def longest_run(mask: np.ndarray) -> tuple[int, int | None]:
    best, at, run = 0, None, 0
    for i, m in enumerate(mask):
        run = run + 1 if m else 0
        if run > best:
            best, at = run, i - run + 1
    return best, at


def top_change(top: np.ndarray, fps: int = FPS) -> np.ndarray:
    """Per-second cosine change of the top-camera embedding, 5 s rolling median."""
    e = np.asarray(top[::fps], dtype=np.float32)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    return pd.Series(1 - (e[1:] * e[:-1]).sum(1)).rolling(5, center=True, min_periods=1).median().to_numpy()


def gripper_closes(g: np.ndarray, fps: int = FPS) -> np.ndarray:
    """Frames where a gripper closes (hysteresis between 30% and 70% of its range in this episode)."""
    lo, hi = np.percentile(g, 2), np.percentile(g, 98)
    if hi - lo < 1e-6:
        return np.array([], dtype=int)
    x = (g - lo) / (hi - lo)
    closed_is_low = np.median(x) > 0.5          # most of the time open = high: closing goes down
    x = 1 - x if not closed_is_low else x
    events, state = [], "open" if x[0] > 0.5 else "closed"
    for i in range(0, len(x), fps // 10):        # 10 Hz is plenty
        if state == "open" and x[i] < 0.3:
            state = "closed"
            events.append(i)
        elif state == "closed" and x[i] > 0.7:
            state = "open"
    return np.array(events, dtype=int)


def episode_signals(ep: int, length: int, starts: dict[int, float], top: np.ndarray, state: np.ndarray,
                    n_stages: int, joint_dims: list[int], gripper_dims: list[int], fps: int = FPS,
                    last_stage: int | None = None) -> dict:
    """last_stage: the stage whose start ends the idle / pause window (default the last stage, n_stages - 1; with a
    finishing stage the final fold)."""
    s = {k: v for k, v in starts.items() if k < n_stages}
    order = sorted(s)
    bounds = [s[k] for k in order] + [length]
    durations = {k: (bounds[i + 1] - bounds[i]) / fps for i, k in enumerate(order)}
    last_start = s.get(n_stages - 1 if last_stage is None else last_stage, length)
    sec_before_last = int(last_start // fps)
    # idle / pause count from the first stage's start: frames before it are Not started (progress held at 0, see
    # labels.py), so waiting there is no stall. Labels that start at frame 0 (every file before --not-started) give
    # first_sec 0, i.e. the original windows.
    first_sec = int(min(s.values()) // fps) if s else 0
    stop = max(sec_before_last - 1, 0)

    change = top_change(top, fps)[first_sec:stop]
    idle, idle_at = longest_run(change < 0.015)
    idle_at = None if idle_at is None else idle_at + first_sec

    joints = state[::fps][:, joint_dims]
    speed = np.abs(np.diff(joints, axis=0)).max(1)               # largest joint change per second
    still_thr = np.percentile(speed, 10) * 1.5 if len(speed) else 0.0   # "barely moving", relative to this episode
    pause, pause_at = longest_run(speed[first_sec:stop] < still_thr)
    pause_at = None if pause_at is None else pause_at + first_sec

    closes_per_stage = {k: 0 for k in order}
    for d in gripper_dims:
        for f in gripper_closes(state[:, d], fps):
            k = max([k for k in order if s[k] <= f], default=None)
            if k is not None:
                closes_per_stage[k] += 1
    return {"episode": ep, "length_s": length / fps, "durations": durations, "closes": closes_per_stage,
            "idle_s": idle, "idle_at_s": idle_at, "pause_s": int(pause), "pause_at_s": pause_at,
            "stages_present": len(order), "stages_in_order": order == sorted(order)}


def score(cfg_path: str, stages: str, compare: str | None, out: str, pct: float = 90.0,
          episodes: list[int] | None = None, joint_dims: list[int] | None = None,
          gripper_dims: list[int] | None = None, set_overrides: list[str] | None = None,
          label_out: str | None = None, progress_out: str | None = None,
          allow_flags: tuple[str, ...] = ("length_pct", "disagree_s", "grip_excess")) -> pd.DataFrame:
    cfg = load_config(cfg_path, set_overrides or [])
    names = list(cfg.stages.names)
    n = len(names)
    finishing = cfg.stages.get("finishing")
    optional = {names.index(finishing)} if finishing else set()      # may be absent without making an episode incomplete
    required = [k for k in range(n) if k not in optional]
    last_stage = None if not optional else max(required)
    sm = cfg.get("smoothness", {}) or {}
    joint_dims = joint_dims or list(sm.get("joint_dims", []))
    gripper_dims = gripper_dims or list(sm.get("gripper_dims", []))
    d = Path(cfg.cache_dir)
    index = pd.read_parquet(d / "index.parquet").set_index("episode_index")
    top = np.load(d / "emb_top.npy", mmap_mode="r")
    state = np.load(d / "state.npy", mmap_mode="r")
    if not joint_dims:
        joint_dims = [i for i in range(state.shape[1]) if i not in gripper_dims]
    starts = load_stage_starts(stages, n, names)
    other = load_stage_starts(compare, n, names) if compare else {}
    eps = [e for e in (episodes or sorted(starts)) if e in index.index and e in starts]

    rows = []
    for ep in eps:
        r0, ln = int(index.loc[ep, "row_start"]), int(index.loc[ep, "length"])
        rows.append(episode_signals(ep, ln, starts[ep], top[r0:r0 + ln], np.asarray(state[r0:r0 + ln]),
                                    n, joint_dims, gripper_dims, last_stage=last_stage))
    # per-stage medians across the set -> ratios / excess
    med_dur = {k: np.median([r["durations"][k] for r in rows if k in r["durations"]]) for k in range(n)}
    med_cl = {k: np.median([r["closes"][k] for r in rows if k in r["closes"]]) for k in range(n)}
    table = []
    for r in rows:
        ratio = max((v / med_dur[k] for k, v in r["durations"].items() if med_dur[k] > 0), default=np.nan)
        excess = sum(max(0, v - med_cl[k]) for k, v in r["closes"].items())
        dis = np.nan
        if r["episode"] in other:
            a, b = starts[r["episode"]], other[r["episode"]]
            diffs = [abs(a[k] - b[k]) / FPS for k in range(1, n) if k in a and k in b]
            dis = max(diffs) if diffs else np.nan
        table.append({"episode": r["episode"], "length_s": round(r["length_s"], 1), "stage_ratio": round(ratio, 2),
                      "idle_s": r["idle_s"], "pause_s": r["pause_s"], "grip_excess": excess,
                      "disagree_s": dis, "stages_present": r["stages_present"]})
    t = pd.DataFrame(table).set_index("episode")
    t["length_pct"] = t["length_s"].rank(pct=True) * 100
    checks = ["stage_ratio", "idle_s", "pause_s", "grip_excess", "disagree_s", "length_pct"]
    thr = {c: (float(np.nanpercentile(t[c], pct)) if t[c].notna().any() else np.nan) for c in checks}
    thr["length_pct"] = pct
    for c in checks:
        # strictly above the percentile; idle/pause/excess also need a minimum to count (5 s / 1 extra close)
        floor = {"idle_s": 5, "pause_s": 5, "grip_excess": 1, "stage_ratio": 1.5, "disagree_s": 3}.get(c, -np.inf)
        t[f"flag_{c}"] = (t[c] > thr[c]) & (t[c] >= floor)
    t["n_flags"] = t[[f"flag_{c}" for c in checks]].sum(1)
    t["missing_stages"] = [any(k not in starts[e] for k in required) for e in t.index]
    # episodes the label file itself marks unusable (`_exclude_episodes`, e.g. test episodes Claude could not label;
    # sarm_pipeline/pseudo.py copies it from the test file): always in the incomplete lists below
    listed = [] if stages.endswith(".parquet") else json.loads(Path(stages).read_text()).get("_exclude_episodes", [])
    incomplete = sorted({int(e) for e in t.index[t["missing_stages"]]} | {int(e) for e in listed})
    t["status"] = np.select([t["missing_stages"], t["n_flags"] == 0, t["n_flags"] == 1],
                            ["incomplete", "smooth", "borderline"], "rough")
    t["flags"] = t.apply(lambda r: " ".join(c for c in checks if r[f"flag_{c}"]), axis=1)

    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    t.drop(columns=[f"flag_{c}" for c in checks]).to_csv(o / "smoothness.csv")
    summary = {"stages_source": stages, "compare_source": compare, "percentile": pct,
               "thresholds": {k: (None if v != v else round(v, 3)) for k, v in thr.items()},
               "counts": t["status"].value_counts().to_dict(), "n": len(t),
               "flag_counts": {c: int(t[f"flag_{c}"].sum()) for c in checks}}
    (o / "summary.json").write_text(json.dumps(summary, indent=1))
    (o / "smooth_episodes.json").write_text(json.dumps(sorted(int(e) for e in t.index[t["status"] == "smooth"])))
    (o / "incomplete_episodes.json").write_text(json.dumps(incomplete))
    (o / "not_smooth_episodes.json").write_text(json.dumps(sorted(int(e) for e in t.index[t["status"] != "smooth"])))
    if label_out:                                   # versioned list for training (reward_model.train_episodes_file)
        import hashlib
        import subprocess
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        except Exception:
            commit = "unknown"
        sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest() if f and Path(f).is_file() else None
        Path(label_out).parent.mkdir(parents=True, exist_ok=True)
        Path(label_out).write_text(json.dumps({
            "_meta": {"made_by": "sarm_pipeline.smoothness", "config": cfg_path, "cache_dir": str(d),
                      "stages_source": stages, "stages_sha256": sha(stages), "compare_source": compare,
                      "compare_sha256": sha(compare), "percentile": pct, "thresholds": summary["thresholds"],
                      "counts": summary["counts"], "git_commit": commit},
            "episodes": sorted(int(e) for e in t.index[t["status"] == "smooth"]),
            "incomplete": incomplete}, indent=1))
        print(f"[smoothness] smooth list -> {label_out}")
    if progress_out:                                # progress-training list: smooth + borderline with a harmless flag
        ok = (t["status"] == "smooth") | ((t["status"] == "borderline") & t["flags"].isin(list(allow_flags)))
        eps = sorted(int(e) for e in t.index[ok])
        Path(progress_out).parent.mkdir(parents=True, exist_ok=True)
        Path(progress_out).write_text(json.dumps({
            "_meta": {"made_by": "sarm_pipeline.smoothness", "rule": "smooth, or borderline whose single flag is one of "
                      + ", ".join(allow_flags), "stages_source": stages, "percentile": pct,
                      "thresholds": summary["thresholds"], "counts": {"smooth": int((t["status"] == "smooth").sum()),
                      "borderline_added": int(ok.sum() - (t["status"] == "smooth").sum())}},
            "episodes": eps, "incomplete": incomplete}, indent=1))
        print(f"[smoothness] progress list ({len(eps)} episodes) -> {progress_out}")
    print(json.dumps(summary, indent=1))
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--stages", required=True, help="segments json or predictions parquet")
    ap.add_argument("--compare", help="second stage source, for disagreement")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pct", type=float, default=90.0)
    ap.add_argument("--label-out", help="also write the smooth list with provenance, e.g. labels/smooth_hqf_end.json")
    ap.add_argument("--progress-out", help="also write smooth + harmless-borderline list, e.g. labels/progress_train_hqf_end.json")
    ap.add_argument("--allow-flags", nargs="*", default=["length_pct", "disagree_s", "grip_excess"])
    args = ap.parse_args()
    score(args.config, args.stages, args.compare, args.out, args.pct, set_overrides=args.set, label_out=args.label_out,
          progress_out=args.progress_out, allow_flags=tuple(args.allow_flags))


if __name__ == "__main__":
    main()
