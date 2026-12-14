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
Each sample gets at most one of stall / splice / rewind.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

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

    @property
    def cameras(self) -> list[str]:
        return list(self.emb)


def load_cache(cache_dir: str | Path, cameras: list[str], stage_names: list[str], progress_mode: str,
               train_episodes: list[int], in_memory: bool = True, segments_override: str | None = None) -> Cache:
    """Load the cache and build labels. Stats (state normalization, stage shares) come from train episodes only."""
    cache_dir = Path(cache_dir)
    index = pd.read_parquet(cache_dir / "index.parquet")
    episodes = [int(e) for e in index["episode_index"]]
    length = dict(zip(episodes, index["length"].astype(int)))
    row_start = dict(zip(episodes, index["row_start"].astype(int)))
    segments = {int(k): v for k, v in json.loads((cache_dir / "segments.json").read_text()).items()}
    if segments_override:          # relabeled episodes (e.g. labels/hand_train_end.json) replace the dataset's
        segments.update({int(k): v for k, v in json.loads(Path(segments_override).read_text()).items()
                         if not k.startswith("_")})
    text = torch.load(cache_dir / "text.pt")
    if text["stage_names"][:-1] != list(stage_names):
        raise ValueError("cache was built with different stage names; rebuild it with `embed`")

    train_rows = np.concatenate([np.arange(row_start[e], row_start[e] + length[e]) for e in train_episodes])
    raw_state = np.load(cache_dir / "state.npy")
    mean = raw_state[train_rows].mean(0)
    std = np.maximum(raw_state[train_rows].std(0), 1e-6)

    alpha = stage_shares([segments[e] for e in train_episodes], list(stage_names))
    stage = np.empty(len(raw_state), dtype=np.int64)
    progress = np.empty(len(raw_state), dtype=np.float32)
    for e in episodes:
        s, p = episode_labels(length[e], segments[e], list(stage_names), alpha, progress_mode)
        stage[row_start[e]:row_start[e] + length[e]] = s
        progress[row_start[e]:row_start[e] + length[e]] = p

    emb = {}
    for cam in cameras:
        arr = np.load(cache_dir / f"emb_{cam}.npy", mmap_mode="r")
        emb[cam] = np.ascontiguousarray(arr) if in_memory else arr
    return Cache(episodes, length, row_start, emb, ((raw_state - mean) / std).astype(np.float32), stage, progress,
                 text["stage_names"], text["stage_emb"], text["task_emb"], mean, std, alpha)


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


class WindowDataset(Dataset):
    """mode = "stage" (stage estimator) or "reward" (reward model)."""

    def __init__(self, cache: Cache, episodes: list[int], mode: str, n_obs_steps: int, frame_gap: int,
                 max_rewind_steps: int = 0, rewind_prob: float = 0.0, stage_window: str = "episode",
                 anchors: np.ndarray | None = None, stall_prob: float = 0.0, splice_prob: float = 0.0,
                 splice_s: tuple[float, float] = (5.0, 30.0), fps: int = 30, elapsed_time: bool = False,
                 soft_boundary_s: float = 0.0):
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
        self.fps = fps
        self.elapsed_time = elapsed_time          # extra state input: seconds since episode start / 60 (wall clock)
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
        target differs from the frame shown (stall), and the kind of edit (none/rewind/stall/splice)."""
        rng = rng or TORCH_RNG
        u = rng.random() if (self.stall_prob or self.splice_prob) else 1.0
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
        k = self.sample_rewind(row, rng)
        return self.window(row, k), {}, "rewind" if k else "none"

    def use_manifest(self, m: dict) -> None:
        """Serve fixed, precomputed samples (build_manifest) instead of random augmentation."""
        self.manifest = m
        self.anchors = m["anchor"]

    def sample(self, i: int) -> tuple[int, list[int], dict[int, int]]:
        m = getattr(self, "manifest", None)
        if m is not None:
            row = int(m["anchor"][i])
            fr, tg = m["frames"][i], m["targets"][i]
            keep = fr >= 0
            frames = fr[keep].tolist()
            targets = {int(j): int(t) for j, (f, t) in enumerate(zip(fr[keep], tg[keep])) if f != t}
            return row, frames, targets
        row = int(self.anchors[i])
        if self.mode == "reward":
            frames, targets, _ = self.augment(row)
        else:
            frames, targets = self.window(row), {}
        return row, frames, targets

    def __getitem__(self, i: int) -> dict:
        row, frames, targets = self.sample(i)
        n = len(frames)
        idx = np.asarray(frames)
        c = self.c
        img = np.zeros((len(c.cameras), self.slots, next(iter(c.emb.values())).shape[1]), dtype=np.float32)
        for k, cam in enumerate(c.cameras):
            img[k, :n] = c.emb[cam][idx]
        state = np.zeros((self.slots, c.state.shape[1] + int(self.elapsed_time)), dtype=np.float32)
        state[:n, :c.state.shape[1]] = c.state[idx]
        if self.elapsed_time:
            start = self.ep_bounds[row, 0]
            state[:n, -1] = (self.slot_times(row, n) - start) / self.fps / 60.0
        progress = np.zeros(self.slots, dtype=np.float32)
        progress[:n] = c.progress[idx]
        for slot, frame in targets.items():
            progress[slot] = c.progress[frame]
        # the label is the stage of what the anchor slot shows (differs from `row` after stall/splice)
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
    kind[i]    : 0 none, 1 rewind, 2 stall, 3 splice
    Same seed + same anchors + same settings -> identical arrays, so every edit can be inspected and the
    training set reproduced exactly."""
    rng = SeededRng(seed)
    n = len(ds.anchors) * variants
    frames = np.full((n, ds.slots), -1, dtype=np.int64)
    targets = np.full((n, ds.slots), -1, dtype=np.int64)
    kind = np.zeros(n, dtype=np.int8)
    anchor = np.repeat(np.asarray(ds.anchors, dtype=np.int64), variants)
    codes = {"none": 0, "rewind": 1, "stall": 2, "splice": 3}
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
