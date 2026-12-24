"""Ordered decoding of per-frame stage probabilities over a whole episode.

A demo moves through the stages in order, so instead of taking each frame's argmax we find
the most likely stage sequence that only moves forward (Viterbi):

  [dummy before start] -> stage 0 -> stage 1 -> ... -> stage S-1 -> [dummy after end]

The dummy class is shared: the chain's first state is "not started yet" (before the first touch), its last state
"done"; the chain's order alone keeps them apart (stage_bias / enter_penalty touch only "done"). Models trained on
labels that start at frame 0 have seen no dummy before the first stage, so they rarely use the first state.

Moving to the next state costs `switch_penalty` (in log-probability units), skipping k states
costs an extra `skip_penalty * k`. By default backward moves are not allowed.

Optional backward moves (`back_penalty`, default None = forbidden, output identical to before): a failure or an undo
(the shirt falls back to mid second fold during the final fold) can then be decoded as a move back to an earlier stage.
Moving back k chain steps (stage i -> stage i - k, or done -> stage S - k) costs `back_penalty + skip_penalty * (k - 1)`,
i.e. the same per-stage extra a forward skip pays; done -> last stage is one step. Keep back_penalty >= skip_penalty:
below it, single steps back on consecutive frames (k * back_penalty) undercut one k-step jump. The way back forward pays
the normal switch penalties again, so a short excursion back and forth costs about back_penalty + switch_penalty and
is only taken when the earlier stage wins by more than that in summed log-probability. Never back into the pre-start
"not started" state (work, once begun, is not un-begun; the shared dummy class would otherwise let an after-done
stretch become "not started"). Done may go back into a stage (a finished shirt that gets messed up), same cost.
ordered_viterbi's back_penalty is per *decoded frame*: evidence is summed over decoded frames, so the same number is
worth ~5x fewer seconds at stride 1 than at stride 5. The config key eval.decode_back_penalty is therefore in stride-1
(30 fps) units and evaluate.add_decoded divides it by the eval stride (back_penalty_per_frame): 320 -> 64 at stride 5.
With backward moves on, metrics that assume a forward-only path can shift: evaluate.finishing_metrics (first
finishing / done frame after the first stage), scripts/eval_task_end.py (done = end of the last final-fold-or-later
run) and augment_episode.py's called_done all still use their forward-only definitions on the decoded sequence.

Optional, both off by default (the whole-episode stage labeler sets them from `episode_stage.decode_*`):
  stage_bias     (S + 1,) log-probability added at every step to stage k's state; the last entry goes to
                 the dummy state *after* the end (= done), never to the one before the start. A per-step
                 bias moves boundaries: +b on "done" ends the last stage earlier, +b on stage k holds it longer.
  enter_penalty  (S + 1,) extra one-off cost for entering stage k (last entry: done). A one-off cost changes
                 whether a short run is kept, not where a well-supported boundary sits.
"""
from __future__ import annotations

import numpy as np


def ordered_viterbi(probs: np.ndarray, switch_penalty: float = 5.0, skip_penalty: float = 5.0,
                    stage_bias=None, enter_penalty=None, back_penalty: float | None = None) -> np.ndarray:
    """probs: (T, S + 1) per-frame probabilities, last column = dummy. Returns (T,) stage indices.
    back_penalty: None = only forward moves; a number allows backward moves at that cost (module docstring)."""
    n_stages = probs.shape[1] - 1
    dummy = n_stages
    emit_class = np.array([dummy] + list(range(n_stages)) + [dummy])     # chain state -> class
    logp = np.log(np.clip(probs, 1e-6, 1.0))[:, emit_class]               # (T, n_states)
    n = len(emit_class)
    if stage_bias is not None:                                            # states after the pre-start dummy
        logp = logp + np.r_[0.0, _per_stage(stage_bias, n_stages, "stage_bias")]

    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    trans = np.full((n, n), -np.inf)                                      # trans[from, to]
    trans[i == j] = 0.0
    fwd = j > i
    trans[fwd] = -(switch_penalty + skip_penalty * (j[fwd] - i[fwd] - 1))
    if enter_penalty is not None:
        enter = np.r_[0.0, _per_stage(enter_penalty, n_stages, "enter_penalty")]
        trans[fwd] -= enter[j[fwd]]
    back_penalty = check_back_penalty(back_penalty)
    if back_penalty is not None:                                          # back to an earlier stage, never pre-start
        bwd = (j < i) & (j >= 1)
        trans[bwd] = -(back_penalty + skip_penalty * (i[bwd] - j[bwd] - 1))

    T = len(logp)
    score = logp[0] + np.where(np.arange(n) <= 1, 0.0, -np.inf)           # start in pre-dummy or stage 0
    back = np.zeros((T, n), dtype=np.int64)
    for t in range(1, T):
        cand = score[:, None] + trans                                     # (from, to)
        back[t] = cand.argmax(0)
        score = cand.max(0) + logp[t]
    path = np.empty(T, dtype=np.int64)
    path[-1] = int(score.argmax())
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return emit_class[path]


def check_back_penalty(value) -> float | None:
    """None (also the strings none / null / off / "", as a --set override may pass them) or a finite number >= 0;
    anything else (negative, NaN, inf, text) raises ValueError, since it would break the Viterbi."""
    if value is None or (isinstance(value, str) and value.strip().lower() in ("", "none", "null", "off")):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"back_penalty must be None or a finite number >= 0, got {value!r}") from None
    if not np.isfinite(v) or v < 0:
        raise ValueError(f"back_penalty must be None or a finite number >= 0, got {value!r}")
    return v


def back_penalty_per_frame(value, stride: int) -> float | None:
    """eval.decode_back_penalty (stride-1 / 30 fps units) -> ordered_viterbi's per-decoded-frame back_penalty."""
    v = check_back_penalty(value)
    if int(stride) < 1:
        raise ValueError(f"stride must be >= 1, got {stride!r}")
    return None if v is None else v / int(stride)


def _per_stage(values, n_stages: int, name: str) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    if v.shape != (n_stages + 1,):
        raise ValueError(f"{name} needs {n_stages + 1} values (one per stage, then done), got {list(values)}")
    return v
