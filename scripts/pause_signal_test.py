"""Stage-1 sample test: can "how much the top-camera picture changes per second" find Claude's pauses (holds), and do
sharper SigLIP embeddings (384 px) or a crop of the shirt area tell done from not-done better?

No API calls, no box: frames come from the local dataset (data/high_quality_folding), SigLIP runs on the laptop.

    .venv/bin/python scripts/pause_signal_test.py sheet     # crop check contact sheet -> reports/pause_signal/crop_check.png
    .venv/bin/python scripts/pause_signal_test.py embed     # 1 fps top-camera embeddings -> cache/pause_signal/emb/<ep>.npz
    .venv/bin/python scripts/pause_signal_test.py analyze   # tables -> reports/pause_signal/summary.md (+ csv, png)

Episodes: the 94 Claude seed episodes (labels/claude_seed_v5h.json, tuning only) and the 42 usable Claude test
episodes (labels/claude_test_v5h.json, reporting only). One frame per second: pipeline frame 30 t, t = 0, 1, ...

Embedding variants (SigLIP-2 base, fp16 on MPS):
  b224     google/siglip2-base-patch16-224, full 640x480 frame squashed to 224x224 by the decoder (AREA), exactly as
           sarm_pipeline/embed.py does, so it equals what SARM2 sees.
  b384     google/siglip2-base-patch16-384, full frame squashed to 384x384 the same way.
  crop224  / crop384: the fixed square CROP (x0, y0, x1, y1) of the full frame (table area where the shirt is folded and
           ends up), resized with AREA to 224 / 384, embedded with the 224 / 384 model.

Pause signal (per second t): change[t] = 1 - cos(e_t, e_{t+1}) (last second repeats the one before), smoothed over w
seconds (window [t - w//2, t - w//2 + w - 1], so w=2 is the mean of the change into and out of t). Families:
  raw     log(change)
  norm    log(change / the episode's median change)            (per-episode scale; uses no label)
  arm     norm - beta * log(arm speed / the episode's median)  (low = picture changes little for the arm motion)
  joints  observation.state only: all-16 speed, arm-joint speed (no grippers), gripper change (joint_features)
  learned logistic regression on the seed fold seconds (hold vs not) over picture-change features, joint features
          (arm / gripper motion, gripper values) or both; score = -logit (which inputs carry the signal)
Rule: inside a fold stage (first / second / third / final fold; never slide, not started, done) score < cutoff for
>= 2 consecutive seconds (a run never crosses a stage change) = pause. Smoothing, normalization, beta and cutoff are
tuned on the seed episodes (best per-second F1 vs Claude's seed `_hold`); the test episodes are scored once with them.
Scored over the seconds inside Claude's fold stages, with the rule applied inside (i) Claude's stage boundaries or
(ii) the stage labeler's decoded boundaries (runs/es_v5_ens test predictions); gold is always Claude's `_hold`.
Baseline: the stage labeler's hold head (runs/es_v5h_ens p_hold), per second.

Done: (a) logistic regression per embedding variant, last 8 s of the final fold (not done) vs first 8 s of done
(done), trained on seed, tested on test; per test episode the first second from the final-fold start where
P(done) > 0.5 for 2 s. (b) signal candidate: last second with a big change (score above a cutoff) from the
final-fold start on, + 1 s; and a correction of the labeler's done (moved back to the candidate when the candidate is
more than 1 s earlier).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FPS = 30
TOP = "observation.images.base"
DATA_ROOT = ROOT / "data/high_quality_folding"
SEED_FILE = ROOT / "labels/claude_seed_v5h.json"
TEST_FILE = ROOT / "labels/claude_test_v5h.json"
DONE_FILE = ROOT / "labels/claude_done_v5.json"
LAB_STAGE = ROOT / "runs/es_v5_ens/episode_stage/predictions_test.parquet"
LAB_HOLD = ROOT / "runs/es_v5h_ens/episode_stage/predictions_test.parquet"
CACHE = ROOT / "cache/pause_signal"
OUT = ROOT / "reports/pause_signal"

CKPT = {224: "google/siglip2-base-patch16-224", 384: "google/siglip2-base-patch16-384"}
CROP = (96, 16, 544, 464)               # x0, y0, x1, y1 in the 640x480 frame: 448 px square (see crop_check.png)
VARIANTS = {"b224": (224, False), "b384": (384, False), "crop224": (224, True), "crop384": (384, True)}
N_STAGES = 5                            # stage ids 0..4; 5 = outside every stage (not started / done)
FOLD_IDS = (0, 2, 3, 4)                 # stages whose name has the word "fold" (hold.fold_stage_names); 1 = slide
STAGE_SHORT = {0: "first", 1: "slide", 2: "second", 3: "third", 4: "final"}
DONE_WIN = 8                            # seconds on each side of done for the done classifier


# --- helpers (tests/test_pause_signal.py) ---------------------------------------------------------------------------
def cos_change(emb: np.ndarray) -> np.ndarray:
    """(T, D) -> (T,): 1 - cos(e_t, e_{t+1}); the last second repeats the one before (0 for T == 1)."""
    e = np.asarray(emb, dtype=np.float64)
    e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    if len(e) < 2:
        return np.zeros(len(e))
    d = 1.0 - np.sum(e[:-1] * e[1:], axis=1)
    return np.r_[d, d[-1]]


def smooth(x: np.ndarray, w: int) -> np.ndarray:
    """Moving mean over [t - w//2, t - w//2 + w - 1], clipped at the episode edges."""
    x = np.asarray(x, dtype=np.float64)
    if w <= 1:
        return x.copy()
    lo = w // 2
    c = np.r_[0.0, np.cumsum(x)]
    idx = np.arange(len(x))
    a, b = np.clip(idx - lo, 0, len(x)), np.clip(idx - lo + w, 0, len(x))
    return (c[b] - c[a]) / np.maximum(b - a, 1)


def pause_score(change: np.ndarray, speed: np.ndarray | None, family: str, w: int, beta: float = 0.0) -> np.ndarray:
    """Per-second score, low = pause. family raw | norm | arm (see the module doc)."""
    c = smooth(change, w)
    eps = 1e-6
    if family == "raw":
        return np.log(c + eps)
    c = c / max(float(np.median(c)), eps)
    s = np.log(c + 1e-3)
    if family == "norm":
        return s
    if family == "arm":
        v = smooth(speed, w)
        v = v / max(float(np.median(v)), eps)
        return s - beta * np.log(v + 1e-2)
    raise ValueError(family)


def low_runs(score: np.ndarray, cutoff: float, stage: np.ndarray, fold_ids=FOLD_IDS, min_run: int = 2) -> np.ndarray:
    """(T,) bool: score < cutoff inside a fold stage, in runs of >= min_run seconds that do not cross a stage change."""
    m = (np.asarray(score) < cutoff) & np.isin(stage, list(fold_ids))
    out = np.zeros(len(m), dtype=bool)
    i = 0
    while i < len(m):
        if not m[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(m) and m[j + 1] and stage[j + 1] == stage[i]:
            j += 1
        if j - i + 1 >= min_run:
            out[i:j + 1] = True
        i = j + 1
    return out


def joint_features(state: np.ndarray, n_sec: int) -> dict:
    """Per-second joint features from observation.state (F, 16): right arm joints 0-6, right gripper 7, left arm
    joints 8-14, left gripper 15. arm = summed L2 norm of the per-frame change of the 14 arm joints over the second
    (frames [30 t, 30 t + 30)); grip = summed |change| of both grippers; grip_r / grip_l = mean gripper value."""
    s = np.asarray(state, dtype=np.float64)
    d = np.diff(s, axis=0, prepend=s[:1])
    arm = np.linalg.norm(d[:, list(range(7)) + list(range(8, 15))], axis=1)
    grip = np.abs(d[:, 7]) + np.abs(d[:, 15])
    out = {k: np.zeros(n_sec) for k in ("arm", "grip", "grip_r", "grip_l")}
    for t in range(n_sec):
        a, b = t * FPS, min((t + 1) * FPS, len(s))
        if a >= len(s):
            a, b = len(s) - 1, len(s)
        out["arm"][t], out["grip"][t] = arm[a:b].sum(), grip[a:b].sum()
        out["grip_r"][t], out["grip_l"][t] = s[a:b, 7].mean(), s[a:b, 15].mean()
    return out


def prf(pred: np.ndarray, ref: np.ndarray) -> dict:
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    tp, fp, fn = int((pred & ref).sum()), int((pred & ~ref).sum()), int((~pred & ref).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "accuracy": float((pred == ref).mean()) if len(ref) else np.nan,
            "pred_share": float(pred.mean()) if len(pred) else np.nan,
            "ref_share": float(ref.mean()) if len(ref) else np.nan, "n": int(len(ref))}


def seconds_from_frames(intervals, n_sec: int) -> np.ndarray:
    """(n_sec,) bool: second t is inside a [start, end) frame interval at its frame 30 t."""
    f = np.arange(n_sec) * FPS
    m = np.zeros(n_sec, dtype=bool)
    for a, b in intervals or []:
        m |= (f >= a) & (f < b)
    return m


def stages_from_segments(seg, n_sec: int, names: list[str]) -> np.ndarray:
    """Seed segments [names, start_frames, end_frames] -> (n_sec,) stage id at frame 30 t (N_STAGES outside)."""
    f = np.arange(n_sec) * FPS
    out = np.full(n_sec, N_STAGES)
    for name, a, b in zip(*seg):
        out[(f >= a) & (f < b)] = names.index(name)
    return out


def stages_from_seconds(stages_s, n_sec: int) -> np.ndarray:
    """Test `stages_s` (one [start, end) in seconds per stage, position = stage id) -> (n_sec,) stage ids."""
    t = np.arange(n_sec)
    out = np.full(n_sec, N_STAGES)
    for k, (a, b) in enumerate(stages_s):
        out[(t >= a) & (t < b)] = k
    return out


def auroc(score: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney AUROC (ties count half)."""
    score, y = np.asarray(score, float), np.asarray(y, bool)
    pos, neg = score[y], score[~y]
    if not len(pos) or not len(neg):
        return np.nan
    order = np.argsort(np.r_[pos, neg], kind="mergesort")
    allv = np.r_[pos, neg][order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):                                   # average ranks over ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float, iters: int = 30) -> np.ndarray:
    """L2 logistic regression by Newton steps; returns weights with the bias last (bias not penalized).
    (numpy 2 + macOS Accelerate print spurious matmul overflow warnings here; the result is checked finite.)"""
    with np.errstate(all="ignore"):
        w = _newton(X, y, l2, iters)
    if not np.all(np.isfinite(w)):
        raise FloatingPointError("logistic regression did not converge")
    return w


def _newton(X: np.ndarray, y: np.ndarray, l2: float, iters: int) -> np.ndarray:
    Xb = np.c_[X, np.ones(len(X))]
    w = np.zeros(Xb.shape[1])
    pen = np.full(Xb.shape[1], l2)
    pen[-1] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (p - y) / len(y) + pen * w
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb / len(y) + np.diag(pen + 1e-9)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def predict_logreg(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return 1 / (1 + np.exp(-np.clip(np.c_[X, np.ones(len(X))] @ w, -30, 30)))


def first_stable(p: np.ndarray, start: int, thr: float = 0.5, run: int = 2) -> int | None:
    """First second t >= start with p > thr for `run` consecutive seconds (None if never)."""
    ok = np.asarray(p) > thr
    for t in range(max(start, 0), len(ok) - run + 1):
        if ok[t:t + run].all():
            return t
    return None


def last_big_change(score: np.ndarray, cutoff: float, start: int, stop: int | None = None) -> int | None:
    """Done candidate: (last second t in [start, stop) with score[t] > cutoff) + 1; None if none."""
    stop = len(score) if stop is None else min(stop, len(score))
    hit = np.flatnonzero(np.asarray(score[max(start, 0):stop]) > cutoff)
    return None if not len(hit) else int(max(start, 0) + hit[-1] + 1)


def correct_done(labeler_done: float, candidate: float | None, margin: float = 1.0) -> float:
    """Move the labeler's done back to the candidate when the candidate is more than `margin` s earlier."""
    if candidate is not None and candidate < labeler_done - margin:
        return float(candidate)
    return float(labeler_done)


def done_errors(err) -> dict:
    e = np.array([x for x in err if x is not None and np.isfinite(x)], dtype=float)
    miss = sum(1 for x in err if x is None or not np.isfinite(x))
    if not len(e):
        return {"n": 0, "missing": miss}
    return {"n": int(len(e)), "missing": miss, "med_abs": float(np.median(np.abs(e))), "mean": float(e.mean()),
            "within_2s": float((np.abs(e) <= 2).mean()), "late_gt2": int((e > 2).sum()),
            "early_gt2": int((e < -2).sum())}


# --- episodes and frames --------------------------------------------------------------------------------------------
def episode_lists() -> tuple[list[int], list[int]]:
    seed = json.loads(SEED_FILE.read_text())
    test = json.loads(TEST_FILE.read_text())
    excl = set(test.get("_exclude_episodes", []))
    return (sorted(int(k) for k in seed if not k.startswith("_")),
            sorted(int(k) for k in test if not k.startswith("_") and int(k) not in excl))


def _dataset():
    sys.path.insert(0, str(ROOT))
    from sarm_pipeline.v3 import V3Dataset
    return V3Dataset(DATA_ROOT)


def decode_episode(job: dict) -> tuple[int, dict]:
    """1 fps top-camera frames of one episode as the four encoder inputs (uint8, N x S x S x 3)."""
    import av
    want = np.arange(0, job["length"], FPS)
    wanted = {int(job["start"] + f): i for i, f in enumerate(want)}
    out = {k: [None] * len(want) for k in ("full224", "full384", "crop224", "crop384")}
    x0, y0, x1, y1 = CROP
    with av.open(job["path"]) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        first, last = min(wanted), max(wanted)
        if first > 0:
            c.seek(int(first / job["fps"] / s.time_base), stream=s, backward=True)
        for fr in c.decode(s):
            vf = round(float(fr.pts * s.time_base) * job["fps"])
            if vf > last:
                break
            i = wanted.get(vf)
            if i is None or out["full224"][i] is not None:
                continue
            for size in (224, 384):                        # = embed.py: decoder resize of the whole frame, AREA
                out[f"full{size}"][i] = fr.reformat(width=size, height=size, format="rgb24",
                                                    interpolation="AREA").to_ndarray()
            crop = np.ascontiguousarray(fr.to_ndarray(format="rgb24")[y0:y1, x0:x1])
            cf = av.VideoFrame.from_ndarray(crop, format="rgb24")
            for size in (224, 384):
                out[f"crop{size}"][i] = cf.reformat(width=size, height=size, format="rgb24",
                                                    interpolation="AREA").to_ndarray()
    if any(v is None for v in out["full224"]):
        raise RuntimeError(f"episode {job['ep']}: missing frames")
    return job["ep"], {k: np.stack(v) for k, v in out.items()}


def _jobs(ds, eps: list[int]) -> list[dict]:
    pm = ds.pointer_map(eps, {"top": TOP})
    return [{"ep": int(r.episode_index), "length": int(r.length), "start": int(r.video_start_frame), "fps": ds.fps,
             "path": str(ds.video_path(r.video_key, r.chunk_index, r.file_index))} for r in pm.itertuples()]


def cmd_sheet(args) -> None:
    """Contact sheet: frames across seed episodes and stages with the crop box drawn."""
    from PIL import Image, ImageDraw
    ds = _dataset()
    seed_eps, _ = episode_lists()
    seed = json.loads(SEED_FILE.read_text())
    done = json.loads(DONE_FILE.read_text())["done_s"]
    eps = seed_eps[::6]
    W, H = 256, 192
    cols = 5
    sheet = Image.new("RGB", (cols * W, len(eps) * H), "white")
    import av
    for r, job in enumerate(_jobs(ds, eps)):
        names, starts, ends = seed[str(job["ep"])]
        t_done = int(done.get(str(job["ep"]), ends[-1] / FPS))
        times = [starts[0] / FPS + 2, (starts[0] + ends[-1]) / 2 / FPS, starts[-1] / FPS + 2, t_done - 1,
                 min(t_done + 2, job["length"] / FPS - 1)]
        frames = sorted({int(job["start"] + round(t * FPS)) for t in times})
        got = {}
        with av.open(job["path"]) as c:
            s = c.streams.video[0]
            c.seek(int(frames[0] / job["fps"] / s.time_base), stream=s, backward=True)
            for fr in c.decode(s):
                vf = round(float(fr.pts * s.time_base) * job["fps"])
                if vf in frames:
                    got[vf] = fr.to_image()
                if vf >= frames[-1]:
                    break
        for k, vf in enumerate(frames):
            im = got[vf].resize((W, H))
            d = ImageDraw.Draw(im)
            sc = W / 640
            d.rectangle([CROP[0] * sc, CROP[1] * sc, CROP[2] * sc, CROP[3] * sc], outline=(255, 0, 0), width=2)
            d.text((3, 3), f"{job['ep']} t={(vf - job['start']) / FPS:.0f}s", fill=(255, 0, 0))
            sheet.paste(im, (k * W, r * H))
    OUT.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT / "crop_check.png")
    print(f"wrote {OUT / 'crop_check.png'} ({len(eps)} episodes, crop {CROP})")


def cmd_embed(args) -> None:
    import torch
    sys.path.insert(0, str(ROOT))
    from sarm_pipeline.embed import SiglipEncoder, pick_device
    ds = _dataset()
    seed_eps, test_eps = episode_lists()
    eps = seed_eps + test_eps
    (CACHE / "emb").mkdir(parents=True, exist_ok=True)
    # Arm speed per second: L2 norm of the per-frame joint-state change (16 dims incl. grippers), summed over the second.
    sp_path = CACHE / "speed.npz"
    if not sp_path.exists():
        states = ds.read_column(eps, "observation.state")
        sp = {}
        for e in eps:
            v = np.r_[np.linalg.norm(np.diff(states[e], axis=0), axis=1), 0.0]
            n = int(np.ceil(len(v) / FPS))
            sp[str(e)] = np.array([v[t * FPS:(t + 1) * FPS].sum() for t in range(n)], dtype=np.float32)
        np.savez(sp_path, **sp)
    todo = [j for j in _jobs(ds, eps) if not (CACHE / "emb" / f"{j['ep']}.npz").exists()]
    print(f"[embed] {len(eps)} episodes, {len(todo)} to do")
    if not todo:
        return
    device = pick_device("auto")
    enc = {s: SiglipEncoder(CKPT[s], device) for s in (224, 384)}
    t0, n_frames = time.time(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for ep, frames in pool.map(decode_episode, todo):
            res = {}
            for v, (size, crop) in VARIANTS.items():
                x = torch.as_tensor(frames[f"{'crop' if crop else 'full'}{size}"])
                res[v] = np.concatenate([enc[size].images(x[i:i + 64]).cpu().numpy()
                                         for i in range(0, len(x), 64)]).astype(np.float16)
            np.savez(CACHE / "emb" / f"{ep}.npz", **res)
            n_frames += len(frames["full224"])
            print(f"[embed] {ep}: {len(frames['full224'])} s, total {n_frames} frames, "
                  f"{n_frames / (time.time() - t0):.1f} frames/s", flush=True)
    (CACHE / "meta.json").write_text(json.dumps({"ckpt": CKPT, "crop": CROP, "variants": VARIANTS, "fps_step": FPS,
                                                 "seconds": round(time.time() - t0)}))


# --- analysis -------------------------------------------------------------------------------------------------------
def load_all() -> tuple[dict, list[int], list[int]]:
    import pandas as pd
    sys.path.insert(0, str(ROOT))
    from sarm_pipeline.config import load_config
    names = list(load_config(str(ROOT / "configs/hqf_pilot.yaml"), []).stages.names)
    seed_eps, test_eps = episode_lists()
    seed, test = json.loads(SEED_FILE.read_text()), json.loads(TEST_FILE.read_text())
    done = {int(k): float(v) for k, v in json.loads(DONE_FILE.read_text())["done_s"].items()}
    speed = np.load(CACHE / "speed.npz")
    jpath = CACHE / "joints.npz"
    if not jpath.exists():
        states = _dataset().read_column(seed_eps + test_eps, "observation.state")
        np.savez(jpath, **{str(e): np.stack(list(joint_features(st, int(np.ceil(len(st) / FPS))).values()))
                           for e, st in states.items()})
    joints = np.load(jpath)
    lab = pd.read_parquet(LAB_STAGE)
    labh = pd.read_parquet(LAB_HOLD)
    eps = {}
    for split, lst in (("seed", seed_eps), ("test", test_eps)):
        for e in lst:
            z = np.load(CACHE / "emb" / f"{e}.npz")
            emb = {v: z[v].astype(np.float32) for v in VARIANTS}
            T = len(emb["b224"])
            j = joints[str(e)][:, :T]
            d = {"split": split, "T": T, "emb": emb, "speed": speed[str(e)][:T], "done": done.get(e),
                 "joints": dict(zip(("arm", "grip", "grip_r", "grip_l"), j))}
            if split == "seed":
                d["stage"] = stages_from_segments(seed[str(e)], T, names)
                d["hold"] = seconds_from_frames(seed["_hold"].get(str(e), []), T)
            else:
                d["stage"] = stages_from_seconds(test[str(e)]["stages_s"], T)
                d["hold"] = seconds_from_frames(test["_hold"].get(str(e), []), T)
                p = lab[lab.episode_index == e].set_index("frame_index")
                ph = labh[labh.episode_index == e].set_index("frame_index")
                f = np.minimum(np.arange(T) * FPS, p.index.max())
                d["stage_lab"] = p.loc[f, "stage_decoded"].to_numpy()
                d["p_hold"] = ph.loc[f, "p_hold"].to_numpy()
                d["stage_lab_h"] = ph.loc[f, "stage_decoded"].to_numpy()
                fin = np.flatnonzero(p["stage_decoded"].to_numpy() == N_STAGES - 1)
                fi = p.index.to_numpy()
                d["lab_done"] = (fi[fin[-1]] + 1) / FPS if len(fin) else None
                d["lab_final_start"] = int(fi[fin[0]] // FPS) if len(fin) else None
            eps[e] = d
    return eps, seed_eps, test_eps


def pooled(eps: dict, lst: list[int], flags: dict, stage_key: str = "stage", per_stage: bool = False) -> dict:
    """Per-second scores over the seconds inside Claude's fold stages (flags: ep -> (T,) bool)."""
    pr, rf, st = [], [], []
    for e in lst:
        d = eps[e]
        inside = np.isin(d["stage"], FOLD_IDS)
        pr.append(flags[e][inside])
        rf.append(d["hold"][inside])
        st.append(d["stage"][inside])
    pr, rf, st = np.concatenate(pr), np.concatenate(rf), np.concatenate(st)
    out = prf(pr, rf)
    if per_stage:
        for k in FOLD_IDS:
            out[f"f1_{STAGE_SHORT[k]}"] = prf(pr[st == k], rf[st == k])["f1"]
            out[f"ref_{STAGE_SHORT[k]}"] = float(rf[st == k].mean())
            out[f"pred_{STAGE_SHORT[k]}"] = float(pr[st == k].mean())
    return out


def tune(eps: dict, seed_eps: list[int], variant: str | None, family: str) -> dict:
    """Best per-second F1 on the seed episodes over smoothing, beta and cutoff (Claude stage boundaries)."""
    best = {"f1": -1}
    betas = [0.0] if family != "arm" else [0.25, 0.5, 1.0, 2.0]
    for w in ((1,) if family == "learned" else (1, 2, 3, 4, 5)):
        for beta in betas:
            sc = {e: _score(eps[e], variant, family, w, beta) for e in seed_eps}
            allv = np.concatenate([sc[e][np.isin(eps[e]["stage"], FOLD_IDS)] for e in seed_eps])
            for cut in np.unique(np.quantile(allv, np.linspace(0.02, 0.7, 69))):
                fl = {e: low_runs(sc[e], cut, eps[e]["stage"]) for e in seed_eps}
                r = pooled(eps, seed_eps, fl)
                if r["f1"] > best["f1"]:
                    best = {**r, "w": w, "beta": beta, "cutoff": float(cut)}
    return best


def _score(d: dict, variant: str | None, family: str, w: int, beta: float) -> np.ndarray:
    if family in ("speed", "joint_arm", "joint_grip"):    # joints only (no image)
        x = {"speed": d["speed"], "joint_arm": d["joints"]["arm"], "joint_grip": d["joints"]["grip"]}[family]
        v = smooth(x, w)
        return np.log(v / max(float(np.median(v)), 1e-6) + 1e-2)
    if family == "learned":
        return d["learned"][variant]
    return pause_score(cos_change(d["emb"][variant]), d["speed"], family, w, beta)


def learned_features(d: dict, inputs: str, variant: str = "b224") -> np.ndarray:
    """(T, k) per-second features for the learned pause scores: picture = log of the episode-normalized change
    smoothed over 1..5 s; joints = log normalized arm / gripper motion over 1..5 s and the two gripper values."""
    f = []
    if inputs in ("picture", "both"):
        c = cos_change(d["emb"][variant])
        for w in (1, 2, 3, 4, 5):
            x = smooth(c, w)
            f.append(np.log(x / max(float(np.median(x)), 1e-6) + 1e-3))
    if inputs in ("joints", "both"):
        for key in ("arm", "grip"):
            for w in (1, 2, 3, 4, 5):
                x = smooth(d["joints"][key], w)
                f.append(np.log(x / max(float(np.median(x)), 1e-6) + 1e-2))
        f += [d["joints"]["grip_r"] / 30.0, d["joints"]["grip_l"] / 30.0]
    return np.stack(f, axis=1)


def fit_learned(eps: dict, seed_eps: list[int], test_eps: list[int], inputs: str, variant: str) -> str:
    """Logistic regression hold vs not, on the seed seconds inside Claude's fold stages; stores score = -logit
    (low = pause) in d["learned"][key] for every episode. Returns the key."""
    key = f"{inputs}:{variant}"
    X = np.concatenate([learned_features(eps[e], inputs, variant)[np.isin(eps[e]["stage"], FOLD_IDS)]
                        for e in seed_eps])
    y = np.concatenate([eps[e]["hold"][np.isin(eps[e]["stage"], FOLD_IDS)] for e in seed_eps]).astype(float)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    w = fit_logreg((X - mu) / sd, y, 1e-2)
    for e in seed_eps + test_eps:
        Z = (learned_features(eps[e], inputs, variant) - mu) / sd
        with np.errstate(all="ignore"):
            eps[e].setdefault("learned", {})[key] = -(np.c_[Z, np.ones(len(Z))] @ w)
    return key


def done_classifier(eps: dict, seed_eps: list[int], test_eps: list[int], variant: str) -> dict:
    def windows(lst):
        X, y, g = [], [], []
        for e in lst:
            d = eps[e]
            if d["done"] is None:
                continue
            D, T = int(round(d["done"])), d["T"]
            emb = d["emb"][variant]
            emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
            fin = np.flatnonzero(d["stage"] == N_STAGES - 1)
            lo = max(D - DONE_WIN, int(fin[0]) if len(fin) else D - DONE_WIN, 0)
            for t in range(lo, D):
                X.append(emb[t]); y.append(0); g.append(e)
            for t in range(D, min(D + DONE_WIN, T)):
                X.append(emb[t]); y.append(1); g.append(e)
        return np.array(X), np.array(y, float), np.array(g)

    Xs, ys, gs = windows(seed_eps)
    Xt, yt, gt = windows(test_eps)
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-6
    Z = lambda X: (X - mu) / sd                                         # noqa: E731
    # l2 by 5-fold episode-grouped CV on seed (AUROC)
    ug = np.unique(gs)
    rng = np.random.default_rng(0)
    folds = np.array_split(rng.permutation(ug), 5)
    cv = {}
    for l2 in (1e-3, 1e-2, 1e-1, 1.0):
        ps, ts = [], []
        for f in folds:
            te = np.isin(gs, f)
            w = fit_logreg(Z(Xs[~te]), ys[~te], l2)
            ps.append(predict_logreg(w, Z(Xs[te]))); ts.append(ys[te])
        cv[l2] = auroc(np.concatenate(ps), np.concatenate(ts))
    l2 = max(cv, key=cv.get)
    w = fit_logreg(Z(Xs), ys, l2)
    pt = predict_logreg(w, Z(Xt))
    eps["_done_test"] = eps.get("_done_test", {})
    eps["_done_test"][variant] = (pt, yt, gt)
    res = {"variant": variant, "l2": l2, "cv_auroc_seed": cv[l2], "n_train": len(ys), "n_test": len(yt),
           "test_auroc": auroc(pt, yt), "test_acc": float(((pt > 0.5) == (yt > 0.5)).mean())}
    err_c, err_l, est = [], [], {}
    for e in test_eps:
        d = eps[e]
        emb = d["emb"][variant]
        p = predict_logreg(w, Z(emb / np.linalg.norm(emb, axis=1, keepdims=True)))
        fin = np.flatnonzero(d["stage"] == N_STAGES - 1)
        for key, start, errs in (("claude", int(fin[0]) if len(fin) else None, err_c),
                                 ("labeler", d["lab_final_start"], err_l)):
            t = first_stable(p, start) if start is not None else None
            errs.append(None if t is None or d["done"] is None else t - d["done"])
            if key == "labeler":
                est[e] = t
        d.setdefault("p_done", {})[variant] = p
    res.update({f"from_claude_final_{k}": v for k, v in done_errors(err_c).items()})
    res.update({f"from_labeler_final_{k}": v for k, v in done_errors(err_l).items()})
    return res, est


def cmd_analyze(args) -> None:
    import pandas as pd
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    eps, seed_eps, test_eps = load_all()
    print(f"[analyze] {len(seed_eps)} seed + {len(test_eps)} test episodes, "
          f"{sum(eps[e]['T'] for e in eps)} seconds")

    # b224 check against the pipeline cache (cache/local_medium: same encoder, every frame), where it has the episode
    check = _pipeline_check(eps)

    # --- pauses ---
    rows, chosen = [], {}
    configs = [(v, fam) for v in VARIANTS for fam in ("raw", "norm", "arm")]
    configs += [(None, "speed"), (None, "joint_arm"), (None, "joint_grip")]
    for inputs, v in (("joints", "b224"), ("picture", "b224"), ("both", "b224"), ("picture", "crop384"),
                      ("both", "crop384")):
        configs.append((fit_learned(eps, seed_eps, test_eps, inputs, v), "learned"))
    names = {"speed": "joints: all-16 speed", "joint_arm": "joints: arm speed (no grippers)",
             "joint_grip": "joints: gripper change", "joints:b224": "joints only (learned)"}
    for v, fam in configs:
        b = tune(eps, seed_eps, v, fam)
        chosen[(v, fam)] = b
        sc = {e: _score(eps[e], v, fam, b["w"], b["beta"]) for e in test_eps}
        fi = {e: low_runs(sc[e], b["cutoff"], eps[e]["stage"]) for e in test_eps}
        fl = {e: low_runs(sc[e], b["cutoff"], eps[e]["stage_lab"]) for e in test_eps}
        ri, rl = pooled(eps, test_eps, fi, per_stage=True), pooled(eps, test_eps, fl, per_stage=True)
        ins = {e: np.isin(eps[e]["stage"], FOLD_IDS) for e in test_eps}
        au = auroc(-np.concatenate([sc[e][ins[e]] for e in test_eps]),
                   np.concatenate([eps[e]["hold"][ins[e]] for e in test_eps]))
        au_fin = auroc(-np.concatenate([sc[e][eps[e]["stage"] == 4] for e in test_eps]),
                       np.concatenate([eps[e]["hold"][eps[e]["stage"] == 4] for e in test_eps]))
        row = {"variant": names.get(fam if v is None else v, v), "family": fam, "w": b["w"], "beta": b["beta"],
               "cutoff": round(b["cutoff"], 3), "seed_f1": b["f1"], "auroc": au, "auroc_final": au_fin}
        row.update({f"claude_{k}": x for k, x in ri.items()})
        row.update({f"lab_{k}": x for k, x in rl.items()})
        rows.append(row)
        print(f"[pause] {row['variant']:>14} {fam:5} w={b['w']} beta={b['beta']} seed F1 {b['f1']:.3f} | "
              f"test F1 {ri['f1']:.3f} (P {ri['precision']:.2f} R {ri['recall']:.2f}) | labeler bounds "
              f"{rl['f1']:.3f}", flush=True)
    # labeler hold head baseline (p_hold per second; also as pseudo.py intervals: >= 2 s in a decoded fold stage)
    thr_grid = np.round(np.arange(0.1, 0.91, 0.05), 2)
    best_thr = max(thr_grid, key=lambda th: pooled(eps, test_eps, {e: eps[e]["p_hold"] > th for e in test_eps})["f1"])
    for th, tag in ((0.5, "0.5"), (best_thr, f"{best_thr} (best on TEST, optimistic)")):
        raw = {e: eps[e]["p_hold"] > th for e in test_eps}
        ivl = {e: low_runs(-eps[e]["p_hold"], -th, eps[e]["stage_lab_h"]) for e in test_eps}
        ivc = {e: low_runs(-eps[e]["p_hold"], -th, eps[e]["stage"]) for e in test_eps}
        for name, fl, fl2 in (("labeler p_hold per second", raw, raw), ("labeler p_hold >= 2 s runs", ivc, ivl)):
            ri, rl = pooled(eps, test_eps, fl, per_stage=True), pooled(eps, test_eps, fl2, per_stage=True)
            row = {"variant": name, "family": f"thr {tag}", "w": None, "beta": None, "cutoff": th, "seed_f1": np.nan}
            row.update({f"claude_{k}": x for k, x in ri.items()})
            row.update({f"lab_{k}": x for k, x in rl.items()})
            rows.append(row)
    ins = {e: np.isin(eps[e]["stage"], FOLD_IDS) for e in test_eps}
    au = auroc(np.concatenate([eps[e]["p_hold"][ins[e]] for e in test_eps]),
               np.concatenate([eps[e]["hold"][ins[e]] for e in test_eps]))
    au_fin = auroc(np.concatenate([eps[e]["p_hold"][eps[e]["stage"] == 4] for e in test_eps]),
                   np.concatenate([eps[e]["hold"][eps[e]["stage"] == 4] for e in test_eps]))
    for r in rows:
        if r["variant"].startswith("labeler p_hold"):
            r["auroc"], r["auroc_final"] = au, au_fin
    allp = {e: np.isin(eps[e]["stage"], FOLD_IDS) for e in test_eps}
    alll = {e: np.isin(eps[e]["stage_lab"], FOLD_IDS) for e in test_eps}
    row = {"variant": "every fold second = pause (trivial)", "family": "-", "seed_f1": pooled(
        eps, seed_eps, {e: np.isin(eps[e]["stage"], FOLD_IDS) for e in seed_eps})["f1"], "auroc": 0.5,
        "auroc_final": 0.5}
    row.update({f"claude_{k}": x for k, x in pooled(eps, test_eps, allp, per_stage=True).items()})
    row.update({f"lab_{k}": x for k, x in pooled(eps, test_eps, alll, per_stage=True).items()})
    rows.append(row)
    pause = pd.DataFrame(rows)
    pause.to_csv(OUT / "pauses.csv", index=False)

    # --- done ---
    drows, cls_est = [], {}
    for v in VARIANTS:
        r, est = done_classifier(eps, seed_eps, test_eps, v)
        cls_est[v] = est
        drows.append(r)
        print(f"[done-cls] {v}: test AUROC {r['test_auroc']:.3f} acc {r['test_acc']:.3f} | "
              f"done med |err| {r.get('from_labeler_final_med_abs', np.nan):.2f} s", flush=True)
    # paired episode bootstrap: AUROC(variant) - AUROC(b224) on the test windows
    pt0, yt0, gt0 = eps["_done_test"]["b224"]
    ug = np.unique(gt0)
    rng = np.random.default_rng(0)
    boots = [rng.choice(ug, len(ug)) for _ in range(1000)]
    for r in drows:
        pt, yt, gt = eps["_done_test"][r["variant"]]
        diffs = []
        for bs in boots:
            idx = np.concatenate([np.flatnonzero(gt == g) for g in bs])
            diffs.append(auroc(pt[idx], yt[idx]) - auroc(pt0[idx], yt0[idx]))
        r["auroc_minus_b224"] = r["test_auroc"] - auroc(pt0, yt0)
        r["diff_ci_lo"], r["diff_ci_hi"] = np.percentile(diffs, [2.5, 97.5])
    eps.pop("_done_test")
    done_cls = pd.DataFrame(drows)
    done_cls.to_csv(OUT / "done_classifier.csv", index=False)

    lab_err = [eps[e]["lab_done"] - eps[e]["done"] if eps[e]["lab_done"] is not None and eps[e]["done"] is not None
               else None for e in test_eps]
    sig_rows = [{"method": "stage labeler es_v5_ens (as is)", **done_errors(lab_err)}]
    for v in VARIANTS:
        # (b1) the chosen pause score (norm family) with its pause cutoff: last non-pause second + 1
        b = chosen[(v, "norm")]
        # (b2) the raw change (w=1) with a big-change cutoff tuned on seed (min median |err|, Claude final-fold start)
        best = None
        allv = np.concatenate([cos_change(eps[e]["emb"][v]) for e in seed_eps])
        for q in np.linspace(0.5, 0.995, 40):
            cut = float(np.log(np.quantile(allv, q) + 1e-6))
            errs = []
            for e in seed_eps:
                d = eps[e]
                fin = np.flatnonzero(d["stage"] == N_STAGES - 1)
                if d["done"] is None or not len(fin):
                    continue
                c = last_big_change(_score(d, v, "raw", 1, 0), cut, int(fin[0]))
                errs.append(np.inf if c is None else c - d["done"])
            m = float(np.median(np.abs(errs)))
            if best is None or m < best[0]:
                best = (m, cut, q)
        for tag, fam, w, cut in ((f"pause score (norm, w={b['w']}) > pause cutoff", "norm", b["w"], b["cutoff"]),
                                 (f"raw change > seed-tuned cutoff (q{best[2]:.3f})", "raw", 1, best[1])):
            for start_key in ("claude", "labeler"):
                errs, corr, moved = [], [], 0
                for e in test_eps:
                    d = eps[e]
                    fin = np.flatnonzero(d["stage"] == N_STAGES - 1)
                    start = (int(fin[0]) if len(fin) else None) if start_key == "claude" else d["lab_final_start"]
                    c = last_big_change(_score(d, v, fam, w, 0), cut, start) if start is not None else None
                    errs.append(None if c is None or d["done"] is None else c - d["done"])
                    if start_key == "labeler" and d["lab_done"] is not None and d["done"] is not None:
                        corr.append(correct_done(d["lab_done"], c) - d["done"])
                        moved += correct_done(d["lab_done"], c) != d["lab_done"]
                sig_rows.append({"method": f"{v}: {tag}, from {start_key} final-fold start", **done_errors(errs)})
                if start_key == "labeler":
                    sig_rows.append({"method": f"{v}: labeler done corrected by [{tag}]", **done_errors(corr),
                                     "moved": moved})
        # correction with the classifier's done (a)
        ok = [e for e in test_eps if eps[e]["lab_done"] is not None and eps[e]["done"] is not None]
        corr = [correct_done(eps[e]["lab_done"], cls_est[v][e]) - eps[e]["done"] for e in ok]
        moved = sum(correct_done(eps[e]["lab_done"], cls_est[v][e]) != eps[e]["lab_done"] for e in ok)
        sig_rows.append({"method": f"{v}: labeler done corrected by the done classifier", **done_errors(corr),
                         "moved": int(moved)})
    done_sig = pd.DataFrame(sig_rows)
    done_sig.to_csv(OUT / "done_signal.csv", index=False)

    # --- examples ---
    best_row = pause[pause.family.isin(["raw", "norm", "arm"])].sort_values("seed_f1").iloc[-1]
    bv, bf = best_row["variant"], best_row["family"]
    examples = [899, 968] + [e for e in sorted(test_eps, key=lambda e: -eps[e]["hold"].sum()) if e not in (899, 968)][:1]
    ex_txt = _examples(eps, examples, bv, bf, chosen[(bv, bf)])
    _plot_examples(eps, examples, bv, bf, chosen[(bv, bf)])
    _write_summary(pause, done_cls, done_sig, ex_txt, check, (bv, bf), eps, seed_eps, test_eps, time.time() - t0)
    print(f"[analyze] done in {time.time() - t0:.0f} s -> {OUT / 'summary.md'}")


def _pipeline_check(eps: dict) -> dict:
    """Cosine between our b224 and the pipeline cache's top embeddings at the same frames (cache/local_medium)."""
    import pandas as pd
    c = ROOT / "cache/local_medium"
    if not (c / "emb_top.npy").exists():
        return {}
    idx = pd.read_parquet(c / "index.parquet").set_index("episode_index")
    top = np.load(c / "emb_top.npy", mmap_mode="r")
    cos = []
    for e, d in eps.items():
        if e not in idx.index:
            continue
        rs, L = int(idx.loc[e, "row_start"]), int(idx.loc[e, "length"])
        rows = rs + np.arange(0, L, FPS)[:d["T"]]
        a = np.asarray(top[rows], dtype=np.float32)
        b = d["emb"]["b224"]
        cos.append(np.sum(a * b, 1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1))
    if not cos:
        return {}
    cos = np.concatenate(cos)
    return {"episodes": int(sum(1 for e in eps if e in idx.index)), "frames": int(len(cos)),
            "cos_min": float(cos.min()), "cos_median": float(np.median(cos))}


def _strip(arr, chars) -> str:
    return "".join(chars(x) for x in arr)


def _examples(eps, examples, v, fam, b) -> str:
    stage_ch = {0: "1", 1: "S", 2: "2", 3: "3", 4: "4", N_STAGES: "."}
    lines = []
    for e in examples:
        d = eps[e]
        sc = _score(d, v, fam, b["w"], b["beta"])
        flag_c = low_runs(sc, b["cutoff"], d["stage"])
        flag_l = low_runs(sc, b["cutoff"], d["stage_lab"])
        ch = smooth(cos_change(d["emb"][v]), b["w"])
        T = d["T"]
        lines += [f"**Episode {e}** ({T} s, Claude done {d['done']:.0f} s, labeler done "
                  f"{d['lab_done']:.1f} s; Claude held {int(d['hold'].sum())} s, signal {int(flag_c.sum())} s)", "",
                  "```",
                  "second         " + "".join(str(t // 10 % 10) if t % 10 == 0 else " " for t in range(T)),
                  "Claude stage   " + _strip(d["stage"], lambda x: stage_ch[int(x)]),
                  "labeler stage  " + _strip(d["stage_lab"], lambda x: stage_ch[int(x)]),
                  "Claude pause   " + _strip(d["hold"], lambda x: "#" if x else "."),
                  "signal pause   " + _strip(flag_c, lambda x: "#" if x else "."),
                  "  (lab bounds) " + _strip(flag_l, lambda x: "#" if x else "."),
                  "p_hold > 0.5   " + _strip(d["p_hold"] > 0.5, lambda x: "#" if x else "."),
                  "change x1000   " + " ".join(f"{1000 * x:.0f}" for x in ch),
                  "```", ""]
    return "\n".join(lines)


def _plot_examples(eps, examples, v, fam, b) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(examples), 1, figsize=(12, 2.8 * len(examples)), constrained_layout=True)
    for ax, e in zip(np.atleast_1d(axes), examples):
        d = eps[e]
        t = np.arange(d["T"])
        sc = _score(d, v, fam, b["w"], b["beta"])
        flag = low_runs(sc, b["cutoff"], d["stage"])
        ax.fill_between(t, sc.min(), sc.max(), where=d["hold"], step="mid", color="#e8a33d", alpha=0.35,
                        label="Claude pause")
        ax.plot(t, sc, color="#2b6cb0", lw=1.3, label=f"{v} {fam} score (w={b['w']})")
        ax.axhline(b["cutoff"], color="#2b6cb0", ls=":", lw=1, label="cutoff (seed-tuned)")
        ax.scatter(t[flag], np.full(flag.sum(), sc.min()), marker="|", s=80, color="#c53030", label="signal pause")
        ax.axvline(d["done"], color="k", lw=1, label="Claude done")
        ax.axvline(d["lab_done"], color="k", lw=1, ls="--", label="labeler done")
        top = ax.get_ylim()[1]
        for k in FOLD_IDS:
            m = d["stage"] == k
            if m.any():
                ax.axvspan(t[m][0] - 0.5, t[m][-1] + 0.5, color="0.93", zorder=0)
                ax.text((t[m][0] + t[m][-1]) / 2, top, STAGE_SHORT[k], ha="center", va="top", fontsize=8)
        ax.set_title(f"episode {e}", fontsize=10, loc="left")
        ax.set_xlabel("second")
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=4, loc="upper left")
    fig.savefig(OUT / "examples.png", dpi=110)
    plt.close(fig)


def _md(df, cols, fmt=3) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            x = r.get(c)
            if isinstance(x, (float, np.floating)):
                cells.append("" if np.isnan(x) else f"{x:.{fmt}f}")
            else:
                cells.append("" if x is None else str(x))
        body += "| " + " | ".join(cells) + " |\n"
    return head + body


def _write_summary(pause, done_cls, done_sig, ex_txt, check, best, eps, seed_eps, test_eps, secs) -> None:
    fold_t = sum(np.isin(eps[e]["stage"], FOLD_IDS).sum() for e in test_eps)
    held_t = sum(eps[e]["hold"][np.isin(eps[e]["stage"], FOLD_IDS)].sum() for e in test_eps)
    p = pause.rename(columns={"claude_precision": "P", "claude_recall": "R", "claude_f1": "F1", "claude_accuracy": "acc",
                              "claude_pred_share": "held", "lab_precision": "P (lab)", "lab_recall": "R (lab)",
                              "lab_f1": "F1 (lab)", "lab_accuracy": "acc (lab)", "lab_pred_share": "held (lab)"})
    ps = pause.rename(columns={f"claude_f1_{s}": s for s in STAGE_SHORT.values()})
    txt = [
        "# Pause signal and sharper SigLIP: stage-1 sample test",
        "",
        "`scripts/pause_signal_test.py` (sheet / embed / analyze). Gold = Claude's labels (VLM, not human-checked):",
        f"pauses = `_hold` of `labels/claude_{{seed,test}}_v5h.json`, done = `labels/claude_done_v5.json`. Tuned on the "
        f"{len(seed_eps)} seed episodes only; scored on the {len(test_eps)} test episodes. Per second (top camera, "
        "1 fps, frame 30 t). No API calls, no box.",
        "",
        f"Test: {fold_t} seconds inside Claude's fold stages, Claude holds {held_t} of them "
        f"({held_t / fold_t:.1%}).",
        "",
        "Embeddings: b224 = siglip2-base-patch16-224 on the full frame (= the SARM2 cache), b384 = "
        f"siglip2-base-patch16-384 full frame, crop224 / crop384 = crop {CROP} (x0, y0, x1, y1; 448 px square of the "
        "640x480 frame, `crop_check.png`) with the 224 / 384 model.",
    ]
    if check:
        txt += ["", f"b224 check vs the pipeline cache `cache/local_medium` ({check['episodes']} episodes, "
                f"{check['frames']} frames): cosine median {check['cos_median']:.4f}, min {check['cos_min']:.4f}."]
    txt += [
        "",
        "## Pauses (per second, inside Claude's fold stages)",
        "",
        "Signal families: raw = log(change), norm = change / episode median, arm = norm - beta * log(arm speed / "
        "episode median); joints rows use observation.state only (all-16 speed, the 14 arm joints, or the two "
        "grippers' change); learned = logistic regression (hold vs not, seed fold seconds) on picture-change features "
        "(change / episode median smoothed over 1-5 s), joint features (arm and gripper motion over 1-5 s + gripper "
        "values) or both, score = -logit; rule = score < cutoff for >= 2 s inside a fold stage. w (smoothing, s), beta and cutoff tuned "
        "on seed (best F1). Columns without (lab): rule applied inside Claude's stage boundaries; (lab): inside the "
        "stage labeler's decoded boundaries (es_v5_ens). auroc = threshold-free per-second AUROC of the score vs Claude's "
        "pause over the test fold seconds (auroc_final: final-fold seconds only). held = predicted held share (Claude's: see above). The "
        "labeler p_hold rows use the es_v5h_ens hold head; its 'best' threshold is picked on the test set (optimistic).",
        "",
        _md(p, ["variant", "family", "w", "beta", "seed_f1", "auroc", "auroc_final", "P", "R", "F1", "acc", "held",
                "P (lab)", "R (lab)", "F1 (lab)", "acc (lab)", "held (lab)"]),
        "Per fold stage (test F1, Claude boundaries; Claude held share per stage below):",
        "",
        _md(ps, ["variant", "family", "first", "second", "third", "final"]),
    ]
    ref_row = {s: pause.iloc[0][f"claude_ref_{s}"] for s in ("first", "second", "third", "final")}
    txt += ["Claude held share: " + ", ".join(f"{k} {v:.1%}" for k, v in ref_row.items()), ""]
    txt += [
        "## Done",
        "",
        f"(a) Logistic regression per embedding: last {DONE_WIN} s of the final fold (0) vs first {DONE_WIN} s of done "
        "(1), L2 by 5-fold episode-grouped CV on seed. Test AUROC / accuracy over the same windows of the test "
        "episodes; done estimate = first second from the final-fold start (Claude's or the labeler's) with P(done) > "
        "0.5 for 2 s; error = estimate - Claude done (s, + = late). diff_ci = 95% paired bootstrap over test "
        "episodes of the AUROC difference to b224.",
        "",
        _md(done_cls, ["variant", "l2", "cv_auroc_seed", "test_auroc", "auroc_minus_b224", "diff_ci_lo", "diff_ci_hi",
                       "test_acc", "from_claude_final_med_abs",
                       "from_claude_final_mean", "from_claude_final_late_gt2", "from_claude_final_early_gt2",
                       "from_claude_final_missing", "from_labeler_final_med_abs", "from_labeler_final_mean",
                       "from_labeler_final_late_gt2", "from_labeler_final_early_gt2"], fmt=3),
        "(b) Signal candidate = last second with a big change (score above the cutoff) from the final-fold start on, "
        "+ 1 s. Correction: labeler done moved back to the candidate when the candidate is > 1 s earlier. Errors vs "
        "Claude done, seconds.",
        "",
        _md(done_sig, ["method", "n", "missing", "med_abs", "mean", "within_2s", "late_gt2", "early_gt2", "moved"], fmt=2),
        f"## Examples (best seed variant: {best[0]} {best[1]})",
        "",
        "Stage: . outside (not started / done), 1 first fold, S slide, 2 second, 3 third, 4 final. # = pause. "
        "`examples.png` plots the same.",
        "",
        ex_txt,
        f"Run time of `analyze`: {secs:.0f} s.",
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(txt))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sheet")
    e = sub.add_parser("embed")
    e.add_argument("--workers", type=int, default=6)
    sub.add_parser("analyze")
    args = ap.parse_args()
    {"sheet": cmd_sheet, "embed": cmd_embed, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
