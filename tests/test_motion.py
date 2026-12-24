"""Fine joint motion input (window.motion_hz / motion_s, dataset.py): off = unchanged inputs; on = K deltas of the
normalized state per slot at motion_hz, scaled by train-only RMS, zero on stall slots and padding."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from sarm_pipeline import sarm2
from sarm_pipeline.config import load_config
from sarm_pipeline.dataset import (Cache, WindowDataset, build_manifest, load_cache, motion_deltas, motion_lags,
                                   motion_scale)

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["a", "b", "c"]
D = 4


def _cache(lengths=(400, 300), motion=(3, 10)) -> Cache:
    """Two episodes; state = smooth per-dim ramps so motion is known; motion_scale from episode 0 (train) only."""
    n = sum(lengths)
    starts = [0, lengths[0]]
    rng = np.random.default_rng(0)
    t = np.arange(n, dtype=np.float32)[:, None]
    state = (np.sin(t / 20.0 * np.arange(1, D + 1)) + 0.01 * rng.normal(size=(n, D))).astype(np.float32)
    progress = np.concatenate([np.linspace(0, 1, x) for x in lengths]).astype(np.float32)
    emb = {c: rng.normal(size=(n, 8)).astype(np.float16) for c in ("left", "top")}
    c = Cache([0, 1], dict(zip([0, 1], lengths)), dict(zip([0, 1], starts)), emb, state, np.zeros(n, np.int64),
              progress, NAMES + ["dummy"], torch.randn(4, 8), torch.randn(8), np.zeros(D), np.ones(D),
              np.ones(3) / 3)
    if motion:
        c.motion_scale = motion_scale(state, c.row_start, c.length, [0], *motion)
    return c


def _items(ds, idx, seed=1):
    torch.manual_seed(seed)
    return [ds[i] for i in idx]


def test_lags():
    assert motion_lags(0) is None and motion_lags(0.0, 2.0) is None
    assert motion_lags(10, 1.0, 30) == (3, 10)
    assert motion_lags(5, 2.0, 30) == (6, 10)
    with pytest.raises(ValueError):
        motion_lags(100, 1.0, 30)                     # step would be 0 frames


@pytest.mark.parametrize("kw", [dict(mode="stage"), dict(mode="stage", elapsed_time=True),
                                dict(mode="reward", max_rewind_steps=3, rewind_prob=0.8, stall_prob=0.2,
                                     splice_prob=0.2, elapsed_time=True)])
def test_off_is_identical(kw):
    c = _cache(motion=None)
    mode = kw.pop("mode")
    a = _items(WindowDataset(c, [0, 1], mode, 6, 30, **kw), range(0, 700, 7))
    b = _items(WindowDataset(c, [0, 1], mode, 6, 30, motion_hz=0.0, motion_s=1.0, **kw), range(0, 700, 7))
    for x, y in zip(a, b):
        assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)
    assert a[0]["state"].shape[1] == D + int(kw.get("elapsed_time", False))


def test_off_config_unchanged():
    from sarm_pipeline.train import cfg_motion, input_kwargs
    cfg = load_config(ROOT / "configs/smoke.yaml")
    assert cfg_motion(cfg) is None
    assert input_kwargs(cfg) == {"elapsed_time": False, "fps": 30}
    assert sarm2.state_dim(cfg, _cache(motion=None)) == D
    assert cfg_motion(load_config(ROOT / "configs/smoke.yaml", ["window.motion_hz=0"])) is None


def test_values_clamping_and_feature_count():
    c = _cache()
    step, k = 3, 10
    ds = WindowDataset(c, [0, 1], "stage", 6, 30, motion_hz=10, motion_s=1.0, anchors=np.array([350, 405]))
    item = ds[0]
    st = item["state"].numpy()
    assert st.shape == (6, D + k * D)
    frames = ds.window(350)
    np.testing.assert_array_equal(st[:, :D], c.state[frames])
    for slot, f in enumerate(frames):
        want = np.stack([c.state[max(f - j * step, 0)] - c.state[f] for j in range(1, k + 1)]) / c.motion_scale
        np.testing.assert_allclose(st[slot, D:].reshape(k, D), want, rtol=1e-6, atol=1e-6)
    # anchor 405 in episode 1 (starts at row 400): deltas reaching before the start are clamped to row 400
    st = ds[1]["state"].numpy()
    f = ds.window(405)[-1]
    mot = st[-1, D:].reshape(k, D) * c.motion_scale
    np.testing.assert_allclose(mot[0], c.state[402] - c.state[405], atol=1e-6)          # j = 1: 3 frames back
    for j in range(2, k + 1):                                                            # j >= 2: before the start
        np.testing.assert_allclose(mot[j - 1], c.state[400] - c.state[f], atol=1e-6)


def test_stall_slots_zero_others_not_and_padding_zero():
    c = _cache()
    k = 10
    ds = WindowDataset(c, [0, 1], "reward", 6, 30, max_rewind_steps=3, rewind_prob=0.0, stall_prob=1.0,
                       motion_hz=10, motion_s=1.0, anchors=np.array([350]))
    assert ds.slots == 10
    for seed in range(8):
        torch.manual_seed(seed)
        frames, targets, kind = ds.augment(350)
        torch.manual_seed(seed)
        item = ds[0]
        st = item["state"].numpy()
        n = int(item["length"])
        assert kind == "stall" and n == 7
        frozen = sorted(targets)                                   # live stall: every frozen slot has a target
        assert frozen[-1] == 6 and ds.stalled_slots(frames, targets) == frozen
        assert (st[frozen, D:] == 0).all()
        assert all(np.abs(st[s, D:]).sum() > 0 for s in range(1, frozen[0]))   # real history keeps its motion
        assert (st[n:] == 0).all()                                  # padding: state and motion 0


def test_manifest_stall_matches_live_rule():
    c = _cache()
    ds = WindowDataset(c, [0, 1], "reward", 6, 30, max_rewind_steps=3, rewind_prob=0.8, stall_prob=0.3,
                       splice_prob=0.3, motion_hz=10, motion_s=1.0)
    m = build_manifest(ds, seed=3, variants=1)
    ds.use_manifest(m)
    stalls = np.flatnonzero(m["kind"] == 2)
    assert len(stalls) > 20
    for i in stalls[:40]:
        st = ds[int(i)]["state"].numpy()
        tg = m["targets"][i]
        frozen = [s for s in range(1, 7) if all(tg[j] == tg[6] for j in range(s, 7))]
        assert (st[frozen, D:] == 0).all()
    other = np.flatnonzero(m["kind"] == 3)[0]                       # splice: anchor motion from its own frame
    st = ds[int(other)]["state"].numpy()
    f = int(m["frames"][other][6])
    start = 0 if f < 400 else 400
    want = motion_deltas(c.state, np.array([f]), np.array([start]), 3, 10)[0] / c.motion_scale
    np.testing.assert_allclose(st[6, D:].reshape(10, D), want, atol=1e-6)


def test_elapsed_time_stays_last_with_motion():
    c = _cache()
    ds = WindowDataset(c, [0], "stage", 6, 30, elapsed_time=True, motion_hz=10, anchors=np.array([100]))
    st = ds[0]["state"].numpy()
    assert st.shape[1] == D + 10 * D + 1
    assert st[-1, -1] == pytest.approx(100 / 30 / 60)


def test_missing_scale_is_an_error():
    with pytest.raises(ValueError):
        WindowDataset(_cache(motion=None), [0], "stage", 6, 30, motion_hz=10)
    with pytest.raises(ValueError):                                 # scale built for another K
        WindowDataset(_cache(motion=(3, 5)), [0], "stage", 6, 30, motion_hz=10)


def _cache_dir(tmp_path, length=200) -> Path:
    d = tmp_path / "cache"
    d.mkdir()
    rng = np.random.default_rng(0)
    pd.DataFrame({"episode_index": [1, 2], "length": length, "row_start": [0, length]}).to_parquet(d / "index.parquet")
    segs = {str(e): [NAMES, [0, 60, 120], [60, 120, length]] for e in (1, 2)}
    (d / "segments.json").write_text(json.dumps(segs))
    torch.save({"stage_names": NAMES + ["dummy"], "stage_emb": torch.randn(4, 8), "task_emb": torch.randn(8)},
               d / "text.pt")
    state = rng.normal(size=(2 * length, D)).astype(np.float32)
    state[length:] *= 5.0                                            # episode 2 moves much more
    np.save(d / "state.npy", state)
    np.save(d / "emb_top.npy", rng.normal(size=(2 * length, 8)).astype(np.float16))
    return d


def test_scale_from_train_rows_only(tmp_path):
    d = _cache_dir(tmp_path)
    off = load_cache(d, ["top"], NAMES, "stage_aware", [1])
    assert off.motion_scale is None
    c1 = load_cache(d, ["top"], NAMES, "stage_aware", [1], motion=(3, 10))
    c2 = load_cache(d, ["top"], NAMES, "stage_aware", [2], motion=(3, 10))
    np.testing.assert_array_equal(c1.state, off.state)               # state normalization untouched
    assert c1.motion_scale.shape == (10, D)
    want = motion_scale(c1.state, c1.row_start, c1.length, [1], 3, 10)
    np.testing.assert_array_equal(c1.motion_scale, want)
    rows = np.arange(0, 200)                                         # RMS of j = 2 deltas over episode 1 rows only
    delta = c1.state[np.maximum(rows - 6, 0)] - c1.state[rows]
    np.testing.assert_allclose(c1.motion_scale[1], np.sqrt((delta.astype(np.float64) ** 2).mean(0)), rtol=1e-5)
    assert not np.allclose(c1.motion_scale, c2.motion_scale)        # depends on which episodes are train
    # changing a non-train episode's state does not change the scale
    raw = np.load(d / "state.npy")
    raw[200:] = 0.0
    np.save(d / "state.npy", raw)
    np.testing.assert_allclose(load_cache(d, ["top"], NAMES, "stage_aware", [1], motion=(3, 10)).motion_scale,
                               c1.motion_scale, rtol=1e-4)


def test_state_dim_matches_model_input():
    from sarm_pipeline.train import cfg_motion, input_kwargs
    cfg = load_config(ROOT / "configs/smoke.yaml", ["window.motion_hz=10", "window.elapsed_time=true"])
    assert cfg_motion(cfg) == (3, 10)
    assert input_kwargs(cfg) == {"elapsed_time": True, "fps": 30, "motion_hz": 10.0, "motion_s": 1.0}
    cfg3 = cfg.__class__({**cfg, "stages": {**cfg["stages"], "names": NAMES, "groups": {"x": [0, 1], "y": [2]}}})
    c = _cache()
    sd = sarm2.state_dim(cfg3, c)
    assert sd == D + 10 * D + 1
    ds = WindowDataset(c, [0, 1], "reward", 6, 30, max_rewind_steps=3, rewind_prob=0.8, stall_prob=0.2,
                       **input_kwargs(cfg3))
    batch = {k: torch.stack([ds[i][k] for i in range(0, 700, 70)]) for k in ds[0]}
    assert batch["state"].shape[-1] == sd
    stage = sarm2.build_stage_model(cfg3, 8, sd, 2)
    reward = sarm2.build_reward_model(cfg3, 8, sd, 2)
    out = sarm2.reward_forward(reward, stage, batch, c.stage_emb, c.task_emb, sarm2.stage_groups(cfg3), 6,
                               finetune_stage=True)
    assert out["r"].shape == (10, 10) and torch.isfinite(out["r"]).all()


def test_probe_cache_motion_from_edited_order():
    from sarm_pipeline.probes import probe_cache
    c = _cache()
    pc, meta = probe_cache(c, [0])
    assert pc.motion_scale is c.motion_scale
    pid = 0 * 10 + 1                                                  # freeze probe of episode 0
    a = int(0.4 * 400)
    ds = WindowDataset(pc, [pid], "stage", 6, 30, motion_hz=10, motion_s=1.0)
    r0 = pc.row_start[pid]
    held = ds[int(np.flatnonzero(ds.anchors == r0 + a + 300)[0])]["state"].numpy()[-1, D:]     # 10 s into the hold
    moving = ds[int(np.flatnonzero(ds.anchors == r0 + a - 30)[0])]["state"].numpy()[-1, D:]    # before the hold
    # +-3 frames of jitter is not zero motion (short lags see it), but far less than real motion
    assert np.abs(held).mean() < 0.5 * np.abs(moving).mean()
    # an exact repeat of one frame (no jitter) gives exactly zero motion once the window is inside the repeat
    rows = np.r_[np.arange(200), np.full(100, 150)]
    rc = Cache([7], {7: 300}, {7: 0}, {k: v[rows] for k, v in c.emb.items()}, c.state[rows], c.stage[rows],
               c.progress[rows], c.stage_names, c.stage_emb, c.task_emb, c.state_mean, c.state_std, c.alpha,
               motion_scale=c.motion_scale)
    st = WindowDataset(rc, [7], "stage", 6, 30, motion_hz=10, anchors=np.array([260]))[0]["state"].numpy()
    assert (st[-1, D:] == 0).all() and np.abs(st[0, D:]).sum() > 0   # anchor in the repeat; 5 s earlier moving
