"""Hold intervals: frames inside a fold stage where the robot is clearly not folding (adjusting, pressing, rotating,
releasing, reaching, waiting, ...). Stage-aware progress stays flat there (labels.episode_labels, `hold`), so
progress rises only while a fold is being made.

Two sources, one format ({episode: [[start_frame, end_frame), ...]}, the `_hold` key of a segments file):
  Claude's per-second notes (labels/vlm/<run>.frames.parquet, scripts/claude_to_recipe.py --hold): a note is hold when
    it names only not-folding actions (is_hold); runs of at least `min_run` consecutive hold notes inside a fold stage
    become an interval from the first hold note's frame to the next note's frame, clipped to the stage.
  The stage labeler's per-frame p_hold (episode_stage.py, pseudo.py): p_hold > 0.5 for at least `min_run_s` seconds
    inside a decoded fold stage.
Only fold stages get holds (stage names containing the word "fold"); never "Slide t-shirt closer" (dragging the
shirt IS the slide), Not started or done. Another task names its hold stages in the config (`stages.hold_stages`,
configs/box_v1.yaml: every work stage); hold_stage_names() picks the config's list or the fold rule.
"""
from __future__ import annotations

import re

import numpy as np

FPS = 30

# Clearly not folding. Word starts matched in the lower-cased note, so "adjusted", "releases" count too.
HOLD_WORDS = ["adjust", "readjust", "press", "flatten", "smooth", "rotat", "turn", "tidy", "tidi", "straighten",
              "neaten", "refin", "reposition", "position", "nudg", "manipulat", "reshap", "shaping", "rearrang",
              "arrang", "squaring", "settl", "compress", "hover", "idle", "wait", "paus", "retract", "releas",
              "withdraw", "retreat", "leav", "return", "reach", "approach"]
# Whole words / phrases (a stem like "pat" would also match "pattern").
HOLD_PHRASES = ["pat", "pats", "patting", "patted", "no change", "same", "unchanged", "static", "away", "moving to",
                "moves to", "moving off", "back off"]
# Folding actions: a note with one of these is active even if it also has a hold word ("folding/pressing").
# Present-tense verbs only: "folded", "laid" describe a finished state, "adjusting fold" is the noun.
ACTIVE_WORDS = ["folding", "refolding", "re-folding", "folds", "lift", "lifts", "lifting", "lay", "lays", "laying",
                "flip", "flips", "flipping", "grasp", "grasps", "grasping", "grab", "grabs", "grabbing", "pull",
                "pulls", "pulling", "drag", "drags", "dragging", "tuck", "tucks", "tucking", "begin", "begins", "start",
                "starts", "touch", "touches", "touching", "carry", "carries", "carrying", "bring", "brings", "bringing",
                # box packing (prompts/box_claude.yaml); none of these is in a folding hold note
                "lowers", "lowering", "closing", "closes", "swinging", "swings"]
ACTIVE_PHRASES = [r"being (?:\w+[/ ]+)*?(?:folded|laid|lifted|flipped|pulled|tucked)\b",   # "being turned/folded"
                  # box packing: pushing / placing / putting / inserting the fan or a flap, lid or tab. Only with a box
                  # object, because "pushing" and "placing" alone are hold words in the folding notes.
                  r"\b(?:push|plac|put|insert|drop)\w*\b[^.;,]*?\b(?:fan|flaps?|lid|tab)\b"]
# "pulling away", "moves away": leaving, not pulling
_LEAVING = re.compile(r"\b(?:pull\w*|mov\w*|lift\w*)\s+away\b")
_HOLD_RE = re.compile(r"\b(?:" + "|".join(HOLD_WORDS) + r")|\b(?:" + "|".join(HOLD_PHRASES) + r")\b")
_ACTIVE_RE = re.compile(r"\b(?:" + "|".join(ACTIVE_WORDS) + r")\b|" + "|".join(ACTIVE_PHRASES))


def is_hold(note: str | None) -> bool:
    """True when the note names a not-folding action and no folding action. Unclear notes ("strip", "holding top
    edge", "square forming") are active: only what is clearly not folding is flattened."""
    if not note:
        return False
    n = _LEAVING.sub("away", note.lower())
    return bool(_HOLD_RE.search(n)) and not _ACTIVE_RE.search(n)


def fold_stage_names(stage_names: list[str]) -> list[str]:
    """Stages that can hold: the fold stages (name contains the word "fold"), not the slide."""
    return [n for n in stage_names if re.search(r"\bfold\b", n, re.I)]


def hold_stage_names(stage_names: list[str], hold_stages: list[str] | None = None) -> list[str]:
    """Stages that can hold: config stages.hold_stages when given (in stage order), else the fold stages
    (fold_stage_names). The last one is the task's final stage for the done / hold metrics."""
    if hold_stages is None:
        return fold_stage_names(stage_names)
    unknown = [n for n in hold_stages if n not in stage_names]
    if unknown:
        raise ValueError(f"stages.hold_stages {unknown} are not stage names {stage_names}")
    return [n for n in stage_names if n in hold_stages]


def note_holds(frames: list[int], notes: list[str], segments, fold_names: list[str], min_run: int = 2,
               step: int = FPS) -> list[list[int]]:
    """Hold intervals [start, end) in frames from one episode's per-second notes (frames sorted, one note each).
    A note at frame f covers [f, next note's frame); runs of >= min_run hold notes inside one fold stage give
    [first hold note's frame, next note's frame), clipped to the stage. segments = [names, starts, ends]."""
    frames = np.asarray(frames, dtype=np.int64)
    hold = np.array([is_hold(n) for n in notes], dtype=bool)
    nxt = np.r_[frames[1:], frames[-1] + step] if len(frames) else frames
    out = []
    for name, s, e in zip(*segments):
        if name not in fold_names:
            continue
        idx = np.flatnonzero((frames >= s) & (frames < e))
        i = 0
        while i < len(idx):
            if not hold[idx[i]]:
                i += 1
                continue
            j = i
            while j + 1 < len(idx) and hold[idx[j + 1]]:
                j += 1
            if j - i + 1 >= min_run:
                a, b = max(int(frames[idx[i]]), s), min(int(nxt[idx[j]]), e)
                if b > a:
                    out.append([a, b])
            i = j + 1
    return sorted(out)


def prob_holds(p_hold: np.ndarray, stage: np.ndarray, fold_ids, min_run_s: float = 2.0, fps: int = FPS,
               threshold: float = 0.5) -> list[list[int]]:
    """Hold intervals from per-frame hold probabilities (frame 0..T-1): p_hold > threshold inside a fold stage
    (stage in fold_ids), runs of at least min_run_s seconds. A run never crosses a stage change."""
    mask = (np.asarray(p_hold) > threshold) & np.isin(stage, list(fold_ids))
    out, T, min_len = [], len(mask), int(round(min_run_s * fps))
    i = 0
    while i < T:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < T and mask[j + 1] and stage[j + 1] == stage[i]:
            j += 1
        if j - i + 1 >= min_len:
            out.append([i, j + 1])
        i = j + 1
    return out


def hold_mask(length: int, intervals) -> np.ndarray:
    """(length,) bool: True inside any [start, end) interval."""
    m = np.zeros(length, dtype=bool)
    for a, b in intervals or []:
        m[max(int(a), 0):min(int(b), length)] = True
    return m


def hold_scores(preds, ref_hold: dict, fold_ids, ref_col: str = "gold", fps: int = FPS,
                threshold: float = 0.5) -> dict | None:
    """Predicted holds vs reference holds, over the frames inside a reference fold stage of the episodes listed in
    ref_hold ({episode str: intervals}). preds: frame table with p_hold, stage_decoded and the reference stage in
    ref_col (gold.corrected_labels adds `gold`). Two predictions: per_frame (p_hold > threshold) and intervals (as
    pseudo.py writes them: >= 2 s inside a decoded fold stage). None when no episode has both."""
    ref_all, raw_all, iv_all, p_all = [], [], [], []
    for ep, d in preds.groupby("episode_index"):
        if str(ep) not in ref_hold:
            continue
        d = d.sort_values("frame_index")
        f = d["frame_index"].to_numpy()
        n = int(f.max()) + 1
        p, st = np.zeros(n), np.full(n, -1)
        p[f], st[f] = d["p_hold"].to_numpy(), d["stage_decoded"].to_numpy()
        inside = np.isin(d[ref_col].to_numpy(), list(fold_ids))
        ref_all.append(hold_mask(n, ref_hold[str(ep)])[f][inside])
        raw_all.append((p[f] > threshold)[inside])
        p_all.append(p[f][inside])
        iv_all.append(hold_mask(n, prob_holds(p, st, fold_ids, fps=fps, threshold=threshold))[f][inside])
    if not ref_all:
        return None
    ref = np.concatenate(ref_all)
    out = {"episodes": len(ref_all), "fold_frames": int(len(ref)), "ref_hold_frac": float(ref.mean())}
    if threshold != 0.5:
        out["threshold"] = float(threshold)
    for name, pred in (("per_frame", np.concatenate(raw_all)), ("intervals", np.concatenate(iv_all))):
        tp, fp, fn = int((pred & ref).sum()), int((pred & ~ref).sum()), int((~pred & ref).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[name] = {"accuracy": float((pred == ref).mean()), "precision": prec, "recall": rec,
                     "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "pred_hold_frac": float(pred.mean())}
    return out


def auroc(p: np.ndarray, ref: np.ndarray) -> float | None:
    """P(p of a random reference-hold frame > p of a random active frame), ties count half; None without both."""
    p, ref = np.asarray(p, dtype=float), np.asarray(ref, dtype=bool)
    npos, nneg = int(ref.sum()), int((~ref).sum())
    if not npos or not nneg:
        return None
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sp = p[order]
    # average ranks over ties
    _, first, counts = np.unique(sp, return_index=True, return_counts=True)
    avg = first + (counts + 1) / 2.0
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[ref].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def labeled_hold_share(segs: dict, holds: dict, fold_names: list[str]) -> tuple[int, int]:
    """(held frames, fold-stage frames) over the episodes listed in `holds` ({episode: intervals}); segs = {episode:
    [names, starts, ends]}. Claude's holds lie inside fold stages, so held / fold = the share of fold time held."""
    held = fold = 0
    for ep, iv in holds.items():
        if ep not in segs:
            continue
        fold += sum(int(e) - int(s) for n, s, e in zip(*segs[ep]) if n in fold_names)
        held += sum(int(b) - int(a) for a, b in iv)
    return held, fold


def predicted_hold_share(episodes: list[tuple[np.ndarray, np.ndarray]], fold_ids, threshold: float,
                         min_run_s: float = 2.0, fps: int = FPS) -> float:
    """Share of decoded fold-stage frames inside prob_holds intervals at this cutoff, over (p_hold, stage) pairs."""
    held = fold = 0
    for p, st in episodes:
        fold += int(np.isin(st, list(fold_ids)).sum())
        held += sum(b - a for a, b in prob_holds(p, st, fold_ids, min_run_s, fps, threshold))
    return held / fold if fold else 0.0


def share_cutoff(episodes: list[tuple[np.ndarray, np.ndarray]], fold_ids, target: float, min_run_s: float = 2.0,
                 fps: int = FPS, iters: int = 30) -> tuple[float, float]:
    """The p_hold cutoff whose predicted hold share (predicted_hold_share) is closest to `target`. The share only
    falls as the cutoff rises, so bisection. Returns (cutoff, share at it)."""
    share = lambda c: predicted_hold_share(episodes, fold_ids, c, min_run_s, fps)   # noqa: E731
    lo, hi = 0.0, 1.0                    # share(lo) >= target >= share(hi), as far as reachable
    s_lo, s_hi = share(lo), share(hi)
    for _ in range(iters):
        mid = (lo + hi) / 2
        s = share(mid)
        if s >= target:
            lo, s_lo = mid, s
        else:
            hi, s_hi = mid, s
    return (lo, s_lo) if abs(s_lo - target) <= abs(s_hi - target) else (hi, s_hi)
