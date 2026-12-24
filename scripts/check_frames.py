"""Find corrupted (garbled) video frames in LeRobot v3.0 sessions, e.g. the right-wrist frames at ~11-16 s of
wed-tom-elias episode 0 (decoder garbage: horizontal bands of flat, saturated green / yellow / red / purple blocks).

    .venv/bin/python scripts/check_frames.py --config configs/box_bad_noe.yaml --hf-cache --step 3 \
        --out reports/box_frames
    .venv/bin/python scripts/check_frames.py --config configs/box_v1.yaml --step 1 --out reports/box_frames_box

Reads each session's meta/episodes and camera mp4s from its config root (dataset.sessions, dataset.session_roots), or
with --hf-cache from the laptop cache data/hf_cache/<repo with / -> __> (scripts/cut_hf_episodes.py layout; video files
missing there are reported as not checked). Every mp4 is decoded once, front to back (worker processes); every
--step-th frame of each episode is scored at full resolution:
  sat     share of strongly saturated pixels (HSV S > 200, V > 40). Clean frames of these cameras: <= 0.3%;
          corrupted slices are often flat navy blue / green / red: 5-65%.
  gray    share of 8x8 blocks that are flat (std < 1) and mid grey (every channel 128 +- 6): the grey a decoder paints
          where a slice is missing. Clean: <= ~13% (light floor in the left wrist view).
  aniso   mean |vertical gradient| / mean |horizontal gradient|: corrupted slices are smeared sideways. Clean <= ~1.5.
  frozen  the frame is pixel-identical to the previous scored one (a decoder repeating a broken picture).
A frame is garbled when sat >= --sat or gray >= --gray or aniso >= --aniso; frozen repeats of a garbled frame and
frames between two garbled frames at most 1 s apart are counted with them. Thresholds were set on wed-tom-elias
episode 0 and fri-tom-mat (right wrist, checked by eye) against clean frames of every camera.
Runs of garbled frames closer than 1 s are merged into one stretch.

Writes <out>/frames.parquet (every scored frame), <out>/stretches.csv (garbled stretches: session, episode, camera,
start/end s) and <out>/summary.md (episodes / frames affected per session and camera, files not checked).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def frame_scores(rgb: np.ndarray) -> tuple[float, float, float]:
    """(sat, gray, aniso) of one RGB frame (H, W, 3) uint8."""
    x = rgb.astype(np.float32)
    mx, mn = x.max(-1), x.min(-1)
    s = np.where(mx > 0, (mx - mn) * 255 / np.maximum(mx, 1), 0)
    sat = float(((s > 200) & (mx > 40)).mean())
    g = x.mean(-1)
    h, w = g.shape[0] // 8 * 8, g.shape[1] // 8 * 8
    blk_std = g[:h, :w].reshape(h // 8, 8, w // 8, 8).std(axis=(1, 3))
    blk_mean = x[:h, :w].reshape(h // 8, 8, w // 8, 8, 3).mean(axis=(1, 3))
    gray = float(((blk_std < 1.0) & (np.abs(blk_mean - 128).max(-1) <= 6)).mean())
    aniso = float(np.abs(np.diff(g, axis=0)).mean() / (np.abs(np.diff(g, axis=1)).mean() + 1e-3))
    return sat, gray, aniso


def session_jobs(name: str, root: Path, offset: int, cameras: dict[str, str]) -> tuple[list[dict], list[dict]]:
    """One job per (camera, mp4) with the episode frames it holds; and the files that are missing."""
    files = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"{root}: no meta/episodes")
    meta = pd.concat(pd.read_parquet(f) for f in files).set_index("episode_index").sort_index()
    info_p = root / "meta" / "info.json"
    fps = int(json.loads(info_p.read_text())["fps"]) if info_p.exists() else 30
    fmt = json.loads(info_p.read_text())["video_path"] if info_p.exists() else \
        "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    jobs, missing = {}, []
    for cam, key in cameras.items():
        for ep, r in meta.iterrows():
            c, f = int(r[f"videos/{key}/chunk_index"]), int(r[f"videos/{key}/file_index"])
            path = root / fmt.format(video_key=key, chunk_index=c, file_index=f)
            if not path.exists():
                missing.append({"session": name, "camera": cam, "episode": offset + int(ep), "file": str(path)})
                continue
            j = jobs.setdefault(str(path), {"session": name, "camera": cam, "path": str(path), "fps": fps, "eps": []})
            j["eps"].append((offset + int(ep), round(float(r[f"videos/{key}/from_timestamp"]) * fps),
                             int(r["length"])))
    return list(jobs.values()), missing


def scan(job: dict, step: int) -> list[dict]:
    """Decode one mp4 front to back; score every step-th frame of each of its episodes."""
    fps = job["fps"]
    want = {}
    for ep, start, length in job["eps"]:
        for f in range(0, length, step):
            want[start + f] = (ep, f)
    out, prev = [], {}
    with av.open(job["path"]) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        last = max(want)
        for fr in c.decode(s):
            vf = round(float(fr.pts * s.time_base) * fps)
            if vf > last:
                break
            hit = want.get(vf)
            if hit is None:
                continue
            img = fr.to_ndarray(format="rgb24")
            ep, f = hit
            sat, gray, aniso = frame_scores(img)
            p = prev.get(ep)
            out.append({"session": job["session"], "camera": job["camera"], "episode": ep, "frame": f,
                        "t_s": f / fps, "sat": sat, "gray": gray, "aniso": aniso,
                        "frozen": bool(p is not None and np.array_equal(p, img))})
            prev[ep] = img
    return out


def stretches(df: pd.DataFrame, gap_s: float = 1.0) -> pd.DataFrame:
    """Garbled runs per (session, camera, episode), merged when closer than gap_s."""
    rows = []
    for (sess, cam, ep), d in df[df["garbled"]].groupby(["session", "camera", "episode"]):
        t = np.sort(d["t_s"].to_numpy())
        a = t[0]
        for i in range(1, len(t) + 1):
            if i == len(t) or t[i] - t[i - 1] > gap_s:
                rows.append({"session": sess, "camera": cam, "episode": int(ep), "start_s": round(float(a), 2),
                             "end_s": round(float(t[i - 1]), 2)})
                if i < len(t):
                    a = t[i]
    return pd.DataFrame(rows, columns=["session", "camera", "episode", "start_s", "end_s"])


def mark(df: pd.DataFrame, sat_thr: float, gray_thr: float, aniso_thr: float, fill_s: float = 1.0) -> pd.DataFrame:
    """`garbled` per frame: over a threshold, or a frozen repeat right after a garbled frame, or between two garbled
    frames at most fill_s apart (same episode and camera)."""
    df = df.sort_values(["session", "camera", "episode", "frame"]).reset_index(drop=True)
    g = ((df["sat"] >= sat_thr) | (df["gray"] >= gray_thr) | (df["aniso"] >= aniso_thr)).to_numpy().copy()
    frozen, t = df["frozen"].to_numpy(), df["t_s"].to_numpy()
    for _, idx in df.groupby(["session", "camera", "episode"]).indices.items():
        idx = np.sort(idx)
        for a, b in zip(idx[:-1], idx[1:]):          # frozen repeats of a broken picture
            if g[a] and frozen[b]:
                g[b] = True
        hit = idx[g[idx]]
        for a, b in zip(hit[:-1], hit[1:]):          # short clean-looking gaps inside a garbled stretch
            if t[b] - t[a] <= fill_s:
                g[a:b + 1] = True
    return df.assign(garbled=g)


def summary(df: pd.DataFrame, st: pd.DataFrame, missing: list[dict], args, secs: float) -> str:
    lines = [f"# Garbled-frame check ({time.strftime('%Y-%m-%d')})", "",
             f"`scripts/check_frames.py` {' '.join(sys.argv[1:])}", "",
             f"One frame in {args.step} of every episode ({30 / args.step:g} per s), full resolution. Garbled = "
             f"sat >= {args.sat} or gray >= {args.gray} or aniso >= {args.aniso} (see the script's doc), plus frozen "
             f"repeats of a garbled frame and gaps <= 1 s between garbled frames. {len(df)} frames scored in "
             f"{secs / 60:.1f} min.", "",
             "| session | camera | episodes | episodes with garbled frames | garbled frames | share of frames | "
             "longest stretch (s) |", "|---|---|---|---|---|---|---|"]
    for (sess, cam), d in df.groupby(["session", "camera"]):
        s = st[(st["session"] == sess) & (st["camera"] == cam)]
        longest = float((s["end_s"] - s["start_s"]).max() + args.step / 30) if len(s) else 0.0
        lines.append(f"| {sess} | {cam} | {d['episode'].nunique()} | {d[d['garbled']]['episode'].nunique()} | "
                     f"{int(d['garbled'].sum())} | {d['garbled'].mean():.2%} | {longest:.1f} |")
    lines += ["", f"Frozen (pixel-identical to the previous scored frame) outside garbled runs: "
                  f"{int((df['frozen'] & ~df['garbled']).sum())} frames.", ""]
    if missing:
        m = pd.DataFrame(missing)
        lines += ["Not checked (video file not on disk): " + ", ".join(
            f"{k[0]}/{k[1]} {len(v)} episodes" for k, v in m.groupby(["session", "camera"])), ""]
    lines += ["## Garbled stretches", "", "| session | camera | episode | start s | end s |", "|---|---|---|---|---|"]
    lines += [f"| {r.session} | {r.camera} | {r.episode} | {r.start_s} | {r.end_s} |" for r in st.itertuples()]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/box_v1.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--sessions", nargs="*", help="only these session names")
    ap.add_argument("--hf-cache", action="store_true", help="read data/hf_cache/<repo> instead of the config roots")
    ap.add_argument("--step", type=int, default=3, help="score every Nth frame (1 = all)")
    ap.add_argument("--sat", type=float, default=0.03)
    ap.add_argument("--gray", type=float, default=0.25)
    ap.add_argument("--aniso", type=float, default=1.8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from sarm_pipeline.config import load_config
    from sarm_pipeline.data import sessions
    cfg = load_config(args.config, args.set)
    cams = dict(cfg.dataset.cameras)
    jobs, missing = [], []
    for s in sessions(cfg):
        if args.sessions and s["name"] not in args.sessions:
            continue
        root = ROOT / "data" / "hf_cache" / s["repo_id"].replace("/", "__") if args.hf_cache else Path(s["root"])
        j, m = session_jobs(s["name"], root, s["id_offset"], cams)
        jobs += j
        missing += m
    print(f"[check_frames] {len(jobs)} video files, {len(missing)} (episode, camera) pairs without a file")
    t0, rows = time.time(), []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, part in enumerate(pool.map(scan, jobs, [args.step] * len(jobs))):
            rows += part
            print(f"[check_frames] {i + 1}/{len(jobs)} files, {len(rows)} frames", flush=True)
    df = mark(pd.DataFrame(rows), args.sat, args.gray, args.aniso)
    st = stretches(df)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "frames.parquet")
    st.to_csv(out / "stretches.csv", index=False)
    (out / "summary.md").write_text(summary(df, st, missing, args, time.time() - t0))
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
