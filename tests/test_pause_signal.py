"""scripts/pause_signal_test.py helpers: change signal, run rule, scores, done candidate. Synthetic data only."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pause_signal_test", ROOT / "scripts/pause_signal_test.py")
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)


def test_cos_change_and_smooth():
    e = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], float)
    c = ps.cos_change(e)
    assert np.allclose(c, [0, 1, 0, 0])                    # last repeats the one before
    assert np.allclose(ps.smooth(c, 1), c)
    assert np.allclose(ps.smooth(c, 2), [0, 0.5, 0.5, 0])  # mean of change into and out of t
    assert np.allclose(ps.smooth(c, 3), [0.5, 1 / 3, 1 / 3, 0])


def test_low_runs_fold_only_min_run_and_stage_change():
    score = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0])
    stage = np.array([0, 0, 0, 1, 1, 2, 2, 3, 5])           # 1 = slide, 5 = outside
    f = ps.low_runs(score, 0.5, stage)
    assert f.tolist() == [1, 1, 0, 0, 0, 1, 1, 0, 0]          # slide / outside never; 1-s run in stage 3 dropped
    one = ps.low_runs(np.zeros(4), 0.5, np.array([0, 2, 2, 4]))
    assert one.tolist() == [0, 1, 1, 0]                      # a run does not cross a stage change


def test_prf_and_seconds_masks():
    r = ps.prf(np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0], bool))
    assert r["precision"] == 0.5 and r["recall"] == 0.5 and r["f1"] == 0.5 and r["accuracy"] == 0.5
    assert ps.seconds_from_frames([[30, 90]], 4).tolist() == [0, 1, 1, 0]
    names = ["a", "b", "c"]
    assert ps.stages_from_segments([["a", "c"], [30, 60], [60, 90]], 4, names).tolist() == [5, 0, 2, 5]
    assert ps.stages_from_seconds([[1, 2], [2, 2], [2, 3]], 4).tolist() == [5, 0, 2, 5]


def test_auroc_and_logreg():
    assert ps.auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == 0.75
    assert ps.auroc(np.array([1, 1]), np.array([0, 1])) == 0.5
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] > 0).astype(float)
    w = ps.fit_logreg(X, y, 1e-3)
    assert ps.auroc(ps.predict_logreg(w, X), y) > 0.99


def test_done_helpers():
    p = np.array([0.9, 0.2, 0.6, 0.4, 0.7, 0.8, 0.9])
    assert ps.first_stable(p, 1) == 4
    assert ps.first_stable(p, 0) == 4                        # 0.9 then 0.2: not stable
    assert ps.first_stable(np.zeros(5), 0) is None
    s = np.array([5, 0, 3, 0, 0, 2, 0])
    assert ps.last_big_change(s, 1, 1) == 6                  # last second above cutoff (5) + 1
    assert ps.last_big_change(s, 1, 1, stop=5) == 3
    assert ps.last_big_change(s, 9, 0) is None
    assert ps.correct_done(10.0, 7.0) == 7.0
    assert ps.correct_done(10.0, 9.5) == 10.0                # within the 1 s margin: keep
    assert ps.correct_done(10.0, None) == 10.0
    d = ps.done_errors([1, -3, None, 0.5])
    assert d["n"] == 3 and d["missing"] == 1 and d["late_gt2"] == 0 and d["early_gt2"] == 1


def test_joint_features():
    st = np.zeros((60, 16))
    st[30:, 0] = np.arange(30)                               # right joint 1 moves 1 per frame in second 1
    st[:, 7] = 5.0
    st[45:, 15] = 2.0                                        # left gripper steps by 2 in second 1
    f = ps.joint_features(st, 2)
    assert np.allclose(f["arm"], [0, 29]) and np.allclose(f["grip"], [0, 2])
    assert np.allclose(f["grip_r"], [5, 5]) and np.allclose(f["grip_l"], [0, 1])
