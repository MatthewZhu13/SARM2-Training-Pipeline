"""Training windows built from the embedding cache.

Everything lives in memory as flat per-frame arrays (one row per episode frame):
SigLIP vectors per camera, normalized joint state, stage and progress labels. A sample
is an anchor frame plus a short history window, gathered by row index.

Window layout, matching opensarm's FrameGapLeRobotDataset.get_frame_indices with
n_obs_steps = 6 and frame_gap = 30:
  reward model  [episode start] + 5 frames 1 s apart before the anchor + [anchor]  = 7
  stage model                     5 frames 1 s apart before the anchor + [anchor]  = 6
With less than n_obs_steps * frame_gap frames of history, the history frames are spaced
evenly between the episode start and the anchor instead.

Reward-model training samples may also get 1-3 "rewind" frames appended: recent frames
in reverse order with their (lower) progress, so the model learns that undoing work
lowers progress. Validation and labeling never rewind.

Two more reward-model augmentations (off by default; window.stall_prob / window.splice_prob):
  stall   the last k frames of the window (history and anchor) are frozen on one moment, with a few
          frames of jitter so they are not identical, and their progress target is held flat at
          that moment's value: no visible change means no progress.
  splice  the anchor is replaced by a frame 5-30 s earlier in the same episode while the real recent
          history stays; its target is that earlier, lower progress: the scene looking less done
          than a moment ago means progress went down (a regression in state, not in time).
Two regression augmentations (off by default; window.jump_prob / window.undo_prob), shaped like a regression
looks at labeling time, where it fills the last few history slots as well as the anchor:
  jump    the last k slots (k = 1..n_obs, ending at the anchor) show the same 1 s-spaced stretch shifted d seconds
          earlier (window.jump_s, default 5-30 s; clamped at the episode start, skipped if the anchor would cross
          it); older slots unchanged. The scene jumps back to an earlier, less-done state and stays there.
  undo    the last k slots (k = 2..n_obs) show the episode played backwards from the last un-edited history slot's
          frame (1 s steps back per slot; with k = n_obs, from the moment 1 s before the first history slot);
          skipped if that would cross the episode start. The scene goes from more done to less done.
  Targets are the progress (and the anchor's stage) of the frames shown, in every slot.
Each sample gets at most one of stall / splice / jump / undo / rewind (one uniform draw picks stall, splice, jump or
undo by their probabilities; a skipped or unpicked sample may still rewind).

Fine joint motion (off by default; window.motion_hz > 0, window.motion_s): each slot's state also gets the joint
motion over the last motion_s seconds at motion_hz, K = round(motion_s * motion_hz) deltas
state[max(f - j * step, episode start)] - state[f] (j = 1..K, step = round(fps / motion_hz) frames) of the normalized
state, each divided by its root-mean-square over the train episodes' frames (Cache.motion_scale, from load_cache;
no mean shift, so 0 still means "not moving"). Stall slots (frozen scene) and padding get zeros. Undo slots (clip
played backwards) get the reversed clip's own past: state[min(f + j * step, episode end - 1)] - state[f].
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .hold import hold_mask
from .labels import episode_labels, stage_shares


@dataclass
class Cache:
    episodes: list[int]
    length: dict[int, int]
    row_start: dict[int, int]
    emb: dict[str, np.ndarray]        # camera -> (N, D) float16
    state: np.ndarray                 # (N, state_dim) float32, normalized
    stage: np.ndarray                 # (N,) int64, dummy = number of stages
    progress: np.ndarray              # (N,) float32
    stage_names: list[str]            # includes "dummy" last
    stage_emb: torch.Tensor           # (S + 1, D)
    task_emb: torch.Tensor            # (D,)
    state_mean: np.ndarray
    state_std: np.ndarray
    alpha: np.ndarray                 # stage shares used for stage-aware progress
    hold: np.ndarray | None = None    # (N,) int8 from the label file's `_hold`: 1 hold, 0 active, -1 episode not listed
    motion_scale: np.ndarray | None = None   # (K, state_dim) RMS of the motion deltas on train rows (window.motion_hz)
    # episodes with no stage in their labels (no dataset labels and not in segments_override, e.g. box episodes before
    # the stage labeler has run): stage dummy, progress 0. Only the stage labeler may load them (require_labels).
    unlabeled: list[int] = field(default_factory=list)

    @property
    def cameras(self) -> list[str]:
        return list(self.emb)


def motion_lags(motion_hz: float, motion_s: float = 1.0, fps: int = 30) -> tuple[int, int] | None:
    """(step in frames, number of deltas K) for window.motion_hz / motion_s; None when off (motion_hz <= 0)."""
    if not motion_hz or float(motion_hz) <= 0:
        return None
    step, k = int(round(fps / float(motion_hz))), int(round(float(motion_s) * float(motion_hz)))
    if step < 1 or k < 1:
        raise ValueError(f"window.motion_hz={motion_hz} / motion_s={motion_s} at {fps} fps gives step {step}, K {k}")
    return step, k


def motion_deltas(state: np.ndarray, frames: np.ndarray, ep_start: np.ndarray, step: int, k: int) -> np.ndarray:
    """(len(frames), k, state_dim): state[max(f - j * step, start)] - state[f] for j = 1..k."""
    lags = step * np.arange(1, k + 1)
    prev = np.maximum(np.asarray(frames)[:, None] - lags[None, :], np.asarray(ep_start)[:, None])
    return state[prev] - state[np.asarray(frames)][:, None, :]


def motion_deltas_reversed(state: np.ndarray, frames: np.ndarray, ep_end: np.ndarray, step: int, k: int) -> np.ndarray:
    """motion_deltas for a clip played backwards (undo slots): its past is the later frames,
    state[min(f + j * step, end - 1)] - state[f] for j = 1..k (ep_end exclusive)."""
    lags = step * np.arange(1, k + 1)
    nxt = np.minimum(np.asarray(frames)[:, None] + lags[None, :], np.asarray(ep_end)[:, None] - 1)
    return state[nxt] - state[np.asarray(frames)][:, None, :]


def motion_scale(state: np.ndarray, row_start: dict[int, int], length: dict[int, int], episodes: list[int],
                 step: int, k: int) -> np.ndarray:
    """(k, state_dim) root-mean-square of each motion delta over every frame of `episodes` (floor 1e-3)."""
    sq = np.zeros((k, state.shape[1]), dtype=np.float64)
    n = 0
    for e in episodes:
        s, ln = row_start[e], length[e]
        d = motion_deltas(state, np.arange(s, s + ln), np.full(ln, s), step, k).astype(np.float64)
        sq += (d ** 2).sum(0)
        n += ln
    return np.maximum(np.sqrt(sq / max(n, 1)), 1e-3).astype(np.float32)


def load_cache(cache_dir: str | Path, cameras: list[str], stage_names: list[str], progress_mode: str,
               train_episodes: list[int], in_memory: bool = True, segments_override: str | None = None,
               fixed_shares: dict[str, float] | None = None, text_file: str = "text.pt",
               motion: tuple[int, int] | None = None) -> Cache:
    """Load the cache and build labels. Stats (state normalization, stage shares) come from train episodes only.
    fixed_shares: labels.fixed_shares (labels.stage_shares). text_file: the stage-name text embeddings in cache_dir
    (stages.text_file; another stage list than the one the cache was built with gets its own file, written by
    `python -m sarm_pipeline text`). motion: motion_lags(...) when window.motion_hz is on -> Cache.motion_scale, the
    motion deltas' scale, also from train episodes only."""
    cache_dir = Path(cache_dir)
    index = pd.read_parquet(cache_dir / "index.parquet")
    episodes = [int(e) for e in index["episode_index"]]
    length = dict(zip(episodes, index["length"].astype(int)))
    row_start = dict(zip(episodes, index["row_start"].astype(int)))
    segments = {int(k): v for k, v in json.loads((cache_dir / "segments.json").read_text()).items()}
    holds = {}
    if segments_override:          # relabeled episodes (e.g. labels/hand_train_end.json) replace the dataset's
        over = json.loads(Path(segments_override).read_text())
        segments.update({int(k): v for k, v in over.items() if not k.startswith("_")})
        # `_hold` (scripts/claude_to_recipe.py --hold, pseudo.py): not-folding frames, flat stage-aware progress
        holds = {int(k): v for k, v in over.get("_hold", {}).items()}
    if not (cache_dir / text_file).exists():
        raise FileNotFoundError(f"{cache_dir / text_file} missing; write it with `python -m sarm_pipeline text "
                                f"--config <config>` (stage-name text embeddings)")
    text = torch.load(cache_dir / text_file)
    if text["stage_names"][:-1] != list(stage_names):
        raise ValueError(f"{text_file} was built with different stage names; rebuild it with `embed` (text.pt) or "
                         f"`text` (another stages.text_file)")

    train_rows = np.concatenate([np.arange(row_start[e], row_start[e] + length[e]) for e in train_episodes])
    raw_state = np.load(cache_dir / "state.npy")
    mean = raw_state[train_rows].mean(0)
    std = np.maximum(raw_state[train_rows].std(0), 1e-6)

    if any(segments[e][0] for e in train_episodes):
        alpha = stage_shares([segments[e] for e in train_episodes], list(stage_names), fixed_shares)
    else:       # no train episode has labels (box: the stage labeler's ensemble / pseudo step, before any label file
        # covers them); progress is not used there, and SARM2 training / eval refuse such a cache (require_labels)
        alpha = np.full(len(stage_names), 1.0 / len(stage_names))
        print("[load_cache] no train episode has stage labels: uniform stage shares (stage labeler use only)")
    stage = np.empty(len(raw_state), dtype=np.int64)
    progress = np.empty(len(raw_state), dtype=np.float32)
    hold = np.full(len(raw_state), -1, dtype=np.int8) if holds else None
    unlabeled = []
    for e in episodes:
        if not segments[e][0]:          # nothing to label from (unlabeled dataset, episode not in the override file)
            unlabeled.append(e)
            stage[row_start[e]:row_start[e] + length[e]] = len(stage_names)
            progress[row_start[e]:row_start[e] + length[e]] = 0.0
            continue
        s, p = episode_labels(length[e], segments[e], list(stage_names), alpha, progress_mode, hold=holds.get(e))
        stage[row_start[e]:row_start[e] + length[e]] = s
        progress[row_start[e]:row_start[e] + length[e]] = p
        if hold is not None and e in holds:
            hold[row_start[e]:row_start[e] + length[e]] = hold_mask(length[e], holds[e])

    emb = {}
    for cam in cameras:
        arr = np.load(cache_dir / f"emb_{cam}.npy", mmap_mode="r")
        emb[cam] = np.ascontiguousarray(arr) if in_memory else arr
    state = ((raw_state - mean) / std).astype(np.float32)
    scale = motion_scale(state, row_start, length, train_episodes, *motion) if motion else None
    return Cache(episodes, length, row_start, emb, state, stage, progress,
                 text["stage_names"], text["stage_emb"], text["task_emb"], mean, std, alpha, hold, scale,
                 unlabeled=unlabeled)


def require_labels(cache: Cache, episodes: list[int], what: str) -> None:
    """SARM2 training / evaluation need stage labels for every episode they use (see Cache.unlabeled)."""
    missing = sorted(set(cache.unlabeled) & {int(e) for e in episodes})
    if missing:
        raise ValueError(f"{what}: {len(missing)} episodes have no stage labels {missing[:10]}; give them labels "
                         f"(labels.segments_override, e.g. labels/hand_ens_all_<tag>.json) or exclude them")


def frame_window(idx: int, ep_start: int, n_obs_steps: int, frame_gap: int, include_start: bool) -> list[int]:
    """opensarm's get_frame_indices: [ep_start] + (n_obs_steps - 1) history frames + [idx]."""
    if n_obs_steps <= 1:
        return ([ep_start] if include_start else []) + [idx]
    distance = idx - ep_start
    if distance >= frame_gap * n_obs_steps:
        mid = [idx - frame_gap * j for j in range(n_obs_steps - 1, 0, -1)]
    else:
        mid = [ep_start + round(distance * k / n_obs_steps) for k in range(1, n_obs_steps)]
    frames = ([ep_start] if include_start else []) + mid + [idx]
    for i in range(1, len(frames)):
        frames[i] = max(frames[i], frames[i - 1])
    return frames


def segment_bounds(stage: np.ndarray, row: int, lo: int, hi: int) -> int:
    """First row of the contiguous same-stage run containing `row` (within [lo, hi))."""
    start = row
    while start > lo and stage[start - 1] == stage[row]:
        start -= 1
    return start


class Rng:
    """random() in [0, 1); integers(lo, hi) inclusive of hi."""

    def random(self) -> float: ...

    def integers(self, lo: int, hi: int) -> int: ...


class _TorchRng(Rng):
    # torch RNG: DataLoader reseeds it per worker (numpy's would repeat across workers).
    def random(self) -> float:
        return torch.rand(1).item()

    def integers(self, lo: int, hi: int) -> int:
        return int(torch.randint(int(lo), int(hi) + 1, (1,)).item())


class SeededRng(Rng):
    def __init__(self, seed: int):
        self.g = np.random.default_rng(seed)

    def random(self) -> float:
        return float(self.g.random())

    def integers(self, lo: int, hi: int) -> int:
        return int(self.g.integers(int(lo), int(hi) + 1))


TORCH_RNG = _TorchRng()

# augment() kinds; the index is the manifest's kind code (build_manifest)
KINDS = ("none", "rewind", "stall", "splice", "jump", "undo")


class WindowDataset(Dataset):
    """mode = "stage" (stage estimator) or "reward" (reward model)."""

    def __init__(self, cache: Cache, episodes: list[int], mode: str, n_obs_steps: int, frame_gap: int,
                 max_rewind_steps: int = 0, rewind_prob: float = 0.0, stage_window: str = "episode",
                 anchors: np.ndarray | None = None, stall_prob: float = 0.0, splice_prob: float = 0.0,
                 splice_s: tuple[float, float] = (5.0, 30.0), fps: int = 30, elapsed_time: bool = False,
                 soft_boundary_s: float = 0.0, motion_hz: float = 0.0, motion_s: float = 1.0,
                 jump_prob: float = 0.0, undo_prob: float = 0.0, jump_s: tuple[float, float] = (5.0, 30.0)):
        if mode not in ("stage", "reward"):
            raise ValueError(mode)
        self.c, self.mode = cache, mode
        self.n_obs, self.gap = n_obs_steps, frame_gap
        self.max_rewind = max_rewind_steps if mode == "reward" else 0
        self.rewind_prob = rewind_prob if mode == "reward" else 0.0
        self.stage_window = stage_window
        self.stall_prob = stall_prob if mode == "reward" else 0.0
        self.splice_prob = splice_prob if mode == "reward" else 0.0
        self.splice_frames = (int(splice_s[0] * fps), int(splice_s[1] * fps))
        self.jump_prob = jump_prob if mode == "reward" else 0.0     # regression: last k slots shifted earlier
        self.undo_prob = undo_prob if mode == "reward" else 0.0     # regression: last k slots played backwards
        self.jump_frames = (int(jump_s[0] * fps), int(jump_s[1] * fps))
        total = self.stall_prob + self.splice_prob + self.jump_prob + self.undo_prob
        if total > 1.0 + 1e-9:
            raise ValueError(f"window stall_prob + splice_prob + jump_prob + undo_prob = {total:.3f} > 1")
        self.fps = fps
        self.elapsed_time = elapsed_time          # extra state input: seconds since episode start / 60 (wall clock)
        self.motion = motion_lags(motion_hz, motion_s, fps)   # extra state input: fine joint motion, (step, K) or None
        if self.motion is not None:
            want = (self.motion[1], cache.state.shape[1])
            if cache.motion_scale is None or tuple(cache.motion_scale.shape) != want:
                raise ValueError(f"window.motion_hz is on but the cache's motion_scale is "
                                 f"{None if cache.motion_scale is None else cache.motion_scale.shape}, not {want}: "
                                 f"load the cache with load_cache(..., motion=motion_lags(...))")
        self.soft_w = int(round(soft_boundary_s * fps))
        if self.soft_w > 0:
            self._boundaries(cache)
        rows = [np.arange(cache.row_start[e], cache.row_start[e] + cache.length[e]) for e in episodes]
        # row -> (episode start row, episode end row exclusive)
        self.ep_bounds = np.zeros((len(cache.stage), 2), dtype=np.int64)
        for e in cache.episodes:
            s, n = cache.row_start[e], cache.length[e]
            self.ep_bounds[s:s + n] = (s, s + n)
        self.anchors = np.concatenate(rows) if anchors is None else np.asarray(anchors)
        self.slots = (1 + n_obs_steps if mode == "reward" else n_obs_steps) + self.max_rewind

    def __len__(self) -> int:
        return len(self.anchors)

    def _boundaries(self, cache: Cache) -> None:
        """Per row: frames since its stage run started / until it ends, and the stage before / after."""
        n = len(cache.stage)
        self.d_start = np.zeros(n, np.int64)
        self.d_end = np.zeros(n, np.int64)
        self.prev_stage = np.full(n, -1, np.int64)
        self.next_stage = np.full(n, -1, np.int64)
        for e in cache.episodes:
            s0, ln = cache.row_start[e], cache.length[e]
            st = cache.stage[s0:s0 + ln]
            cut = np.r_[0, np.flatnonzero(np.diff(st)) + 1, ln]
            for i in range(len(cut) - 1):
                a, b = cut[i], cut[i + 1]
                r = np.arange(a, b)
                self.d_start[s0 + r] = r - a
                self.d_end[s0 + r] = b - r              # frames until the next stage starts
                self.prev_stage[s0 + r] = st[a - 1] if i > 0 else -1
                self.next_stage[s0 + r] = st[b] if b < ln else -1

    def soft_target(self, row: int) -> np.ndarray:
        """One-hot stage of `row`, softened within soft_w frames of a stage change (0.5/0.5 at the change)."""
        n_cls = len(self.c.stage_names)
        t = np.zeros(n_cls, np.float32)
        k = int(self.c.stage[row])
        t[k] = 1.0
        if self.soft_w > 0:
            for d, other in ((self.d_start[row], self.prev_stage[row]), (self.d_end[row], self.next_stage[row])):
                if other >= 0 and d < self.soft_w:
                    m = 0.5 * (1.0 - d / self.soft_w)
                    t[other] += m
                    t[k] -= m
        return t

    def slot_times(self, row: int, n: int) -> np.ndarray:
        """Wall-clock row position of each slot: the un-augmented window, then rewind slots continue forward."""
        base = self.window(row)
        extra = n - len(base)
        return np.asarray(base + [row + self.gap * j for j in range(1, extra + 1)][:max(extra, 0)])[:n]

    def window(self, row: int, rewind: int = 0) -> list[int]:
        start, end = self.ep_bounds[row]
        if self.mode == "reward":
            frames = frame_window(row, start, self.n_obs, self.gap, include_start=True)
            # Rewind: the frames just before the anchor, newest first (already in the window).
            frames += [row - self.gap * j for j in range(1, rewind + 1)]
            return frames
        if self.stage_window == "segment":
            start = segment_bounds(self.c.stage, row, start, end)
        return frame_window(row, start, self.n_obs, self.gap, include_start=False)

    def sample_rewind(self, row: int, rng: "Rng | None" = None) -> int:
        rng = rng or TORCH_RNG
        start = self.ep_bounds[row, 0]
        if self.max_rewind == 0 or row <= start + self.n_obs * self.gap or rng.random() >= self.rewind_prob:
            return 0
        max_rewind = min(self.max_rewind, (row - start) // self.gap)
        return rng.integers(1, max_rewind)

    def augment(self, row: int, rng: "Rng | None" = None) -> tuple[list[int], dict[int, int], str]:
        """Frames of the reward window, {slot: frame whose progress is that slot's target} for slots whose
        target differs from the frame shown (stall only), and the kind of edit (KINDS). One uniform draw picks
        stall / splice / jump / undo by their probabilities; with all four at 0 no draw is made (as before)."""
        rng = rng or TORCH_RNG
        u = rng.random() if (self.stall_prob or self.splice_prob or self.jump_prob or self.undo_prob) else 1.0
        start = int(self.ep_bounds[row, 0])
        end = int(self.ep_bounds[row, 1])
        if u < self.stall_prob:
            frames = self.window(row)
            anchor_slot = self.n_obs                      # [start, history x (n_obs - 1), anchor]
            k = rng.integers(2, self.n_obs)               # slots frozen, ending at the anchor
            first = anchor_slot - k + 1
            hold = frames[first]
            targets = {}
            for slot in range(first, anchor_slot + 1):
                frames[slot] = min(max(hold + rng.integers(-3, 3), start), end - 1)
                targets[slot] = hold
            return frames, targets, "stall"
        if u < self.stall_prob + self.splice_prob:
            lo, hi = self.splice_frames
            earlier = row - rng.integers(lo, hi)
            if earlier >= start:
                frames = self.window(row)
                frames[self.n_obs] = earlier                 # the anchor now shows an earlier state
                return frames, {}, "splice"
        elif u < self.stall_prob + self.splice_prob + self.jump_prob:
            k = rng.integers(1, self.n_obs)                  # most recent slots (ending at the anchor) shifted
            shift = rng.integers(*self.jump_frames)
            if row - shift >= start:
                frames = self.window(row)
                for slot in range(self.n_obs - k + 1, self.n_obs + 1):
                    frames[slot] = max(frames[slot] - shift, start)
                return frames, {}, "jump"
        elif u < self.stall_prob + self.splice_prob + self.jump_prob + self.undo_prob:
            k = rng.integers(2, self.n_obs)                  # most recent slots played backwards
            frames = self.window(row)
            first = self.n_obs - k + 1
            base = frames[first - 1] if first > 1 else frames[1] - self.gap   # slot 0 is the episode start
            if base - k * self.gap >= start:
                for i in range(1, k + 1):
                    frames[first + i - 1] = base - i * self.gap
                return frames, {}, "undo"
        k = self.sample_rewind(row, rng)
        return self.window(row, k), {}, "rewind" if k else "none"

    def use_manifest(self, m: dict) -> None:
        """Serve fixed, precomputed samples (build_manifest) instead of random augmentation."""
        self.manifest = m
        self.anchors = m["anchor"]

    def sample(self, i: int) -> tuple[int, list[int], dict[int, int], str]:
        """Anchor row, frames per slot, {slot: target frame} where it differs, and the kind of edit (KINDS)."""
        m = getattr(self, "manifest", None)
        if m is not None:
            row = int(m["anchor"][i])
            fr, tg = m["frames"][i], m["targets"][i]
            keep = fr >= 0
            frames = fr[keep].tolist()
            targets = {int(j): int(t) for j, (f, t) in enumerate(zip(fr[keep], tg[keep])) if f != t}
            return row, frames, targets, KINDS[int(m["kind"][i])]
        row = int(self.anchors[i])
        if self.mode == "reward":
            frames, targets, kind = self.augment(row)
        else:
            frames, targets, kind = self.window(row), {}, "none"
        return row, frames, targets, kind

    def edited_slots(self, row: int, frames: list[int]) -> list[int]:
        """Slots whose frame differs from the un-augmented window (for an undo sample: the slots played backwards;
        live and manifest samples alike)."""
        return [j for j, (f, o) in enumerate(zip(frames, self.window(row))) if f != o]

    def stalled_slots(self, frames: list[int], targets: dict[int, int]) -> list[int]:
        """Slots of a stall sample that show the frozen moment: the run of slots ending at the anchor whose target
        is the anchor's (the same rule from a manifest, which keeps only targets that differ from the frame)."""
        tg = [targets.get(j, f) for j, f in enumerate(frames)]
        j = self.n_obs
        while j > 0 and tg[j - 1] == tg[self.n_obs]:
            j -= 1
        return list(range(j, self.n_obs + 1))

    def __getitem__(self, i: int) -> dict:
        row, frames, targets, kind = self.sample(i)
        n = len(frames)
        idx = np.asarray(frames)
        c = self.c
        img = np.zeros((len(c.cameras), self.slots, next(iter(c.emb.values())).shape[1]), dtype=np.float32)
        for k, cam in enumerate(c.cameras):
            img[k, :n] = c.emb[cam][idx]
        d = c.state.shape[1]
        n_motion = d * self.motion[1] if self.motion else 0
        state = np.zeros((self.slots, d + n_motion + int(self.elapsed_time)), dtype=np.float32)
        state[:n, :d] = c.state[idx]
        if self.motion:                                    # columns d .. d + K*d; padding slots stay 0
            mot = motion_deltas(c.state, idx, self.ep_bounds[idx, 0], *self.motion) / c.motion_scale
            if kind == "stall":                            # frozen scene: the robot looks still
                mot[self.stalled_slots(frames, targets)] = 0.0
            elif kind == "undo":                           # played backwards: its past is the later frames
                sl = self.edited_slots(row, frames)
                mot[sl] = motion_deltas_reversed(c.state, idx[sl], self.ep_bounds[idx[sl], 1],
                                                 *self.motion) / c.motion_scale
            state[:n, d:d + n_motion] = mot.reshape(n, n_motion)
        if self.elapsed_time:
            start = self.ep_bounds[row, 0]
            state[:n, -1] = (self.slot_times(row, n) - start) / self.fps / 60.0
        progress = np.zeros(self.slots, dtype=np.float32)
        progress[:n] = c.progress[idx]
        for slot, frame in targets.items():
            progress[slot] = c.progress[frame]
        # the label is the stage of what the anchor slot shows (differs from `row` after stall/splice/jump/undo)
        anchor = frames[self.n_obs] if self.mode == "reward" else frames[-1]
        anchor = targets.get(self.n_obs, anchor) if self.mode == "reward" else anchor
        return {
            "img": torch.from_numpy(img),                       # (N_cam, slots, D)
            "state": torch.from_numpy(state),                   # (slots, state_dim)
            "progress": torch.from_numpy(progress),             # (slots,), padding = 0
            "length": torch.tensor(n, dtype=torch.int32),
            "stage": torch.tensor(c.stage[anchor], dtype=torch.long),   # anchor stage
            "stage_soft": torch.from_numpy(self.soft_target(int(anchor))),
            "row": torch.tensor(row, dtype=torch.long),
        }


def build_manifest(ds: "WindowDataset", seed: int, variants: int = 3) -> dict:
    """A fixed augmented training set: `variants` pre-drawn samples per anchor, all from one seed.

    frames[i]  : cache rows shown in each slot (-1 = padding)
    targets[i] : cache row whose progress is each slot's target (equal to frames[i] except in a stall)
    kind[i]    : 0 none, 1 rewind, 2 stall, 3 splice, 4 jump, 5 undo (index into KINDS)
    Same seed + same anchors + same settings -> identical arrays, so every edit can be inspected and the
    training set reproduced exactly."""
    rng = SeededRng(seed)
    n = len(ds.anchors) * variants
    frames = np.full((n, ds.slots), -1, dtype=np.int64)
    targets = np.full((n, ds.slots), -1, dtype=np.int64)
    kind = np.zeros(n, dtype=np.int8)
    anchor = np.repeat(np.asarray(ds.anchors, dtype=np.int64), variants)
    codes = {name: code for code, name in enumerate(KINDS)}
    for i, row in enumerate(anchor):
        fr, tg, k = ds.augment(int(row), rng)
        frames[i, :len(fr)] = fr
        t = list(fr)
        for slot, f in tg.items():
            t[slot] = f
        targets[i, :len(t)] = t
        kind[i] = codes[k]
    return {"anchor": anchor, "frames": frames, "targets": targets, "kind": kind, "seed": seed, "variants": variants}


def fixed_anchors(cache: Cache, episodes: list[int], n: int, seed: int) -> np.ndarray:
    """A seeded random subset of frames, reused at every validation check."""
    rows = np.concatenate([np.arange(cache.row_start[e], cache.row_start[e] + cache.length[e]) for e in episodes])
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(rows, size=min(n, len(rows)), replace=False))
