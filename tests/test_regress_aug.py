"""Regression augmentations window.jump_prob / undo_prob (dataset.py): off = unchanged samples and manifests; jump =
the last k slots shifted back in time; undo = the last k slots played backwards (motion from the later frames)."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sarm_pipeline.config import load_config
from sarm_pipeline.dataset import (KINDS, Cache, SeededRng, WindowDataset, build_manifest, motion_deltas,
                                   motion_deltas_reversed, motion_scale)

ROOT = Path(__file__).resolve().parents[1]
D = 4
GAP = 30
N_OBS = 6
LENGTHS = (1500, 1200)                    # 50 s and 40 s at 30 fps


def _cache(motion=(3, 10)) -> Cache:
    """Two episodes; progress rises linearly (so earlier = lower); stages by thirds; smooth state."""
    n = sum(LENGTHS)
    starts = [0, LENGTHS[0]]
    rng = np.random.default_rng(0)
    t = np.arange(n, dtype=np.float32)[:, None]
    state = (np.sin(t / 20.0 * np.arange(1, D + 1)) + 0.01 * rng.normal(size=(n, D))).astype(np.float32)
    progress = np.concatenate([np.linspace(0, 1, x) for x in LENGTHS]).astype(np.float32)
    stage = np.concatenate([np.minimum(np.arange(x) * 3 // x, 2) for x in LENGTHS]).astype(np.int64)
    emb = {c: rng.normal(size=(n, 8)).astype(np.float16) for c in ("left", "top")}
    c = Cache([0, 1], dict(zip([0, 1], LENGTHS)), dict(zip([0, 1], starts)), emb, state, stage, progress,
              ["a", "b", "c", "dummy"], torch.randn(4, 8), torch.randn(8), np.zeros(D), np.ones(D), np.ones(3) / 3)
    if motion:
        c.motion_scale = motion_scale(state, c.row_start, c.length, [0], *motion)
    return c


def _ds(c, **kw):
    base = dict(max_rewind_steps=3, rewind_prob=0.0)
    base.update(kw)
    return WindowDataset(c, [0, 1], "reward", N_OBS, GAP, **base)


@pytest.mark.parametrize("kw", [dict(rewind_prob=0.8, stall_prob=0.2, splice_prob=0.2),
                                dict(rewind_prob=0.8, stall_prob=0.2, splice_prob=0.2, elapsed_time=True,
                                     motion_hz=10, motion_s=1.0),
                                dict(rewind_prob=0.8)])
def test_off_is_identical(kw):
    c = _cache()
    a, b = _ds(c, **kw), _ds(c, jump_prob=0.0, undo_prob=0.0, jump_s=(1.0, 2.0), **kw)
    for ds in (a, b):
        torch.manual_seed(3)
        ds.items = [ds[i] for i in range(0, len(ds), 11)]
    for x, y in zip(a.items, b.items):
        assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)
    ma, mb = build_manifest(a, 5, 2), build_manifest(b, 5, 2)
    assert all(np.array_equal(ma[k], mb[k]) for k in ("anchor", "frames", "targets", "kind"))
    assert not set(np.unique(ma["kind"])) & {4, 5}


def test_stage_mode_ignores_them():
    ds = WindowDataset(_cache(), [0, 1], "stage", N_OBS, GAP, jump_prob=0.5, undo_prob=0.5)
    assert ds.jump_prob == 0.0 and ds.undo_prob == 0.0


def test_probabilities_must_fit():
    with pytest.raises(ValueError):
        _ds(_cache(), stall_prob=0.3, splice_prob=0.3, jump_prob=0.3, undo_prob=0.3)


def test_jump():
    c = _cache()
    ds = _ds(c, jump_prob=1.0, jump_s=(5.0, 30.0))
    rng = SeededRng(0)
    ks, shifts = set(), set()
    for row in list(range(0, 1500, 7)) + list(range(1500, 2700, 7)):
        start = int(ds.ep_bounds[row, 0])
        frames, targets, kind = ds.augment(row, rng)
        orig = ds.window(row)
        if kind != "jump":                               # skipped: the anchor would cross the episode start
            assert kind == "none" and frames == orig
            assert row - start < 30 * 30
            continue
        assert targets == {} and len(frames) == N_OBS + 1 and min(frames) >= start
        edited = [j for j in range(len(frames)) if frames[j] != orig[j]]
        k = N_OBS + 1 - edited[0]
        assert edited == list(range(edited[0], N_OBS + 1)) and 1 <= k <= N_OBS   # a suffix ending at the anchor
        shift = orig[N_OBS] - frames[N_OBS]
        assert 5 * 30 <= shift <= 30 * 30
        for j in edited:                                 # same spacing, shifted back (clamped at the start)
            assert frames[j] == max(orig[j] - shift, start)
        ks.add(k)
        shifts.add(shift)
        # targets: the shown frames' (lower) progress, in every slot the loss covers; stage of the shown anchor
        ds.use_manifest({"anchor": np.array([row]), "frames": np.array([frames]),
                         "targets": np.array([frames]), "kind": np.array([4])})
        item = ds[0]
        del ds.manifest
        assert np.allclose(item["progress"][:N_OBS + 1].numpy(), c.progress[frames])
        assert (item["progress"][edited].numpy() < c.progress[np.asarray(orig)[edited]]).all()
        assert int(item["stage"]) == c.stage[frames[N_OBS]]
    assert ks == set(range(1, N_OBS + 1)) and len(shifts) > 50


def test_undo():
    c = _cache()
    ds = _ds(c, undo_prob=1.0)
    rng = SeededRng(1)
    ks, n_undo = set(), 0
    for row in range(0, 2700, 5):
        start = int(ds.ep_bounds[row, 0])
        frames, targets, kind = ds.augment(row, rng)
        orig = ds.window(row)
        if kind != "undo":
            assert kind == "none" and frames == orig
            continue
        n_undo += 1
        assert targets == {} and min(frames) >= start
        edited = ds.edited_slots(row, frames)
        first, k = edited[0], len(edited)
        assert edited == list(range(first, N_OBS + 1)) and 2 <= k <= N_OBS
        assert frames[:first] == orig[:first]                       # older slots untouched
        base = frames[first - 1] if first > 1 else orig[1] - GAP
        assert [frames[j] for j in edited] == [base - i * GAP for i in range(1, k + 1)]
        assert all(np.diff([frames[j] for j in edited]) < 0)       # strictly decreasing: played backwards
        if first > 1:
            assert frames[first] < frames[first - 1]
        ks.add(k)
        progress = c.progress[frames]
        assert all(np.diff(progress[first:]) < 0)                   # less and less done
    assert ks == set(range(2, N_OBS + 1)) and n_undo > 300


def test_manifest_round_trip_and_targets():
    c = _cache()
    ds = _ds(c, rewind_prob=0.5, stall_prob=0.15, splice_prob=0.15, jump_prob=0.2, undo_prob=0.2)
    m = build_manifest(ds, 7, 2)
    assert {4, 5} <= set(np.unique(m["kind"]).tolist())
    rng = SeededRng(7)                                              # the same draws, live
    live = [ds.augment(int(r), rng) for r in m["anchor"]]
    ds.use_manifest(m)
    for i in np.flatnonzero(np.isin(m["kind"], [4, 5]))[:200]:
        row, frames, targets, kind = ds.sample(int(i))
        fr, tg, k = live[i]
        assert (frames, kind) == (fr, k) and targets == tg == {}
        assert np.array_equal(m["targets"][i], m["frames"][i])     # target = the frame shown
        item = ds[int(i)]
        assert np.allclose(item["progress"][:len(frames)].numpy(), c.progress[frames])
        assert item["progress"][N_OBS] < c.progress[row]           # anchor target lower than the real anchor's
        assert int(item["stage"]) == c.stage[frames[N_OBS]]
    kinds = [KINDS[k] for k in m["kind"]]
    assert {"none", "rewind", "stall", "splice", "jump", "undo"} == set(kinds)


def test_motion_undo_uses_later_frames():
    c = _cache()
    step, k = 3, 10
    ds = _ds(c, undo_prob=1.0, motion_hz=10, motion_s=1.0)
    m = build_manifest(ds, 2, 1)
    ds.use_manifest(m)
    checked = 0
    for i in np.flatnonzero(m["kind"] == 5)[:50]:
        row, frames, _, _ = ds.sample(int(i))
        st = ds[int(i)]["state"].numpy()
        mot = st[:len(frames), D:D + k * D].reshape(len(frames), k, D) * c.motion_scale
        edited = ds.edited_slots(row, frames)
        end = int(ds.ep_bounds[row, 1])
        for j, f in enumerate(frames):
            if j in edited:                                         # reversed clip: its past is the later frames
                want = np.stack([c.state[min(f + l * step, end - 1)] - c.state[f] for l in range(1, k + 1)])
            else:
                want = motion_deltas(c.state, np.array([f]), np.array([int(ds.ep_bounds[row, 0])]), step, k)[0]
            assert np.allclose(mot[j], want, atol=1e-5)
        checked += 1
    assert checked > 10
    # clamped at the episode end
    d = motion_deltas_reversed(c.state, np.array([1498]), np.array([1500]), step, k)
    assert np.allclose(d[0], c.state[1499] - c.state[1498])


def test_jump_motion_is_the_shown_frames_own_past():
    c = _cache()
    ds = _ds(c, jump_prob=1.0, motion_hz=10, motion_s=1.0)
    m = build_manifest(ds, 4, 1)
    ds.use_manifest(m)
    i = int(np.flatnonzero(m["kind"] == 4)[0])
    row, frames, _, _ = ds.sample(i)
    st = ds[i]["state"].numpy()[:len(frames), D:]
    want = motion_deltas(c.state, np.array(frames), ds.ep_bounds[np.array(frames), 0], 3, 10) / c.motion_scale
    assert np.allclose(st, want.reshape(len(frames), -1), atol=1e-5)


def test_mix_frequencies():
    c = _cache()
    ds = _ds(c, rewind_prob=0.5, stall_prob=0.15, splice_prob=0.15, jump_prob=0.15, undo_prob=0.15)
    rng = SeededRng(11)
    rows = [r for r in range(1500) if r >= 1200] + [r for r in range(1500, 2700) if r >= 2600]   # >= 40 s / 37 s in
    rows = (rows * 50)[:20000]
    counts = {k: 0 for k in KINDS}
    for r in rows:
        counts[ds.augment(r, rng)[2]] += 1
    share = {k: v / len(rows) for k, v in counts.items()}
    for k, want in (("stall", 0.15), ("splice", 0.15), ("jump", 0.15), ("undo", 0.15), ("rewind", 0.2),
                    ("none", 0.2)):
        assert abs(share[k] - want) < 0.015, (k, share)


def test_train_settings(tmp_path):
    from sarm_pipeline import train
    c = _cache(motion=None)
    base = [f"output_dir={tmp_path}", "window.stall_prob=0.2", "window.splice_prob=0.2"]
    off = load_config(ROOT / "configs/smoke.yaml", base + ["run_name=r_off"])
    on = load_config(ROOT / "configs/smoke.yaml", base + ["run_name=r_on", "window.jump_prob=0.2",
                                                          "window.undo_prob=0.2", "window.jump_s=[3,10]"])
    assert train.regress_kwargs(off) == {}
    assert train.regress_kwargs(on) == {"jump_prob": 0.2, "undo_prob": 0.2, "jump_s": (3.0, 10.0)}
    for cfg in (off, on):
        ds = _ds(c, rewind_prob=0.8, stall_prob=0.2, splice_prob=0.2, **train.regress_kwargs(cfg))
        train._manifest(cfg, ds, [0, 1])
    m_off = json.loads((tmp_path / "r_off/reward/augment_manifest.json").read_text())
    m_on = json.loads((tmp_path / "r_on/reward/augment_manifest.json").read_text())
    assert set(m_off["settings"]) == {"seed", "variants", "episodes", "n_obs_steps", "frame_gap", "rewind",
                                      "stall_prob", "splice_prob", "splice_s"}
    assert list(m_off["counts"]) == ["none", "rewind", "stall", "splice"]
    assert m_on["settings"]["jump_s"] == [3.0, 10.0] and m_on["settings"]["undo_prob"] == 0.2
    assert m_on["counts"]["jump"] > 0 and m_on["counts"]["undo"] > 0
