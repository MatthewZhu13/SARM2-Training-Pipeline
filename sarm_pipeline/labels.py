"""Per-frame stage and progress labels from per-episode stage boundaries.

Stages come as (name, start_frame, end_frame) with exclusive ends. Frames outside
every stage get the extra "dummy" class.

Progress modes:
  linear       progress = frame / (length - 1)
  stage_aware  progress = P[k] + alpha[k] * tau      (SARM's formula 2)
               alpha[k] = average share of annotated time spent in stage k (train split); with
                          labels.fixed_shares a stage gets a fixed share instead and the others are scaled to the rest
               P[k]     = sum of alpha before stage k
               tau      = position within the stage, 0 -> 1
               Before the first stage progress is 0, after the last it is 1, and in gaps it
               holds the end value of the previous stage.
               With `hold` (frame intervals where the robot is not folding, sarm_pipeline/hold.py) tau counts
               only active frames: tau = active frames of the stage before this frame / active frames of the stage,
               so progress is flat during a hold and reaches the stage's end right after its last active frame.
               A stage with no active frame (or no held frame) stays linear in time.
"""
from __future__ import annotations

import numpy as np

from .hold import hold_mask

Segments = tuple[list[str], list[int], list[int]]


def stage_indices(names: list[str], stage_names: list[str]) -> list[int]:
    unknown = sorted(set(names) - set(stage_names))
    if unknown:
        raise ValueError(f"unknown stage names {unknown}; config stages.names must list them")
    return [stage_names.index(n) for n in names]


def stage_shares(segments: list[Segments], stage_names: list[str], fixed: dict[str, float] | None = None) -> np.ndarray:
    """Average fraction of annotated time spent in each stage, across episodes.

    fixed ({stage name: share}, config labels.fixed_shares): those stages get exactly that share of the bar; the
    other stages share the rest (1 - sum of fixed) in proportion to their average time share, computed over their own
    time only (a fixed stage's frames count for no stage). None / {} = the original shares."""
    fixed = dict(fixed or {})
    unknown = sorted(set(fixed) - set(stage_names))
    if unknown:
        raise ValueError(f"labels.fixed_shares names {unknown} are not config stages")
    rest = 1.0 - sum(float(v) for v in fixed.values())
    if fixed and not (0.0 < rest <= 1.0 and all(float(v) >= 0 for v in fixed.values())):
        raise ValueError(f"labels.fixed_shares {fixed}: shares must be >= 0 and sum below 1")
    free = np.array([n not in fixed for n in stage_names])
    shares = []
    for names, starts, ends in segments:
        dur = np.zeros(len(stage_names))
        for k, s, e in zip(stage_indices(names, stage_names), starts, ends):
            dur[k] += e - s
        if fixed:
            dur[~free] = 0.0
        if dur.sum() > 0:
            shares.append(dur / dur.sum())
    if not shares:
        raise ValueError("no annotated episodes to compute stage shares from")
    alpha = np.mean(shares, axis=0)
    if not fixed:
        return alpha / alpha.sum()
    alpha = alpha / alpha.sum() * rest
    for name, v in fixed.items():
        alpha[stage_names.index(name)] = float(v)
    return alpha


def episode_labels(length: int, segments: Segments, stage_names: list[str], alpha: np.ndarray,
                   mode: str, hold=None) -> tuple[np.ndarray, np.ndarray]:
    """Returns (stage int16 [length], progress float32 [length]); dummy = len(stage_names).
    hold: [[start, end), ...] frames where stage-aware progress stays flat (None = none, the original labels)."""
    dummy = len(stage_names)
    stage = np.full(length, dummy, dtype=np.int16)
    names, starts, ends = segments
    ks = stage_indices(names, stage_names)
    for k, s, e in zip(ks, starts, ends):
        stage[max(s, 0):min(e, length)] = k

    if mode == "linear":
        return stage, (np.arange(length) / max(length - 1, 1)).astype(np.float32)
    if mode != "stage_aware":
        raise ValueError(f"unknown progress mode {mode!r}")

    if not ks:
        raise ValueError("stage_aware progress needs stage segments")
    prior = np.concatenate([[0.0], np.cumsum(alpha)[:-1]])
    progress = np.zeros(length, dtype=np.float64)
    still = hold_mask(length, hold) if hold else None
    held, cursor = 0.0, 0
    for k, s, e in sorted(zip(ks, starts, ends), key=lambda x: x[1]):
        s, e = max(s, cursor), min(e, length)
        progress[cursor:s] = held                       # before the first stage, or a gap
        if e > s:
            active = None if still is None else ~still[s:e]
            if active is not None and 0 < active.sum() < e - s:    # tau over active frames only
                count, n = np.r_[0, np.cumsum(active)[:-1]], int(active.sum())
            else:
                count, n = np.arange(s, e) - s, e - s
            progress[s:e] = prior[k] + alpha[k] * count / n
        held, cursor = prior[k] + alpha[k], max(cursor, e)
    progress[cursor:] = 1.0                             # after the last stage
    return stage, progress.astype(np.float32)
