"""Optional backward moves in decode.ordered_viterbi (back_penalty) and its eval wiring."""
import numpy as np
import pandas as pd
import pytest

from sarm_pipeline.decode import _per_stage, ordered_viterbi


def _reference_viterbi(probs, switch_penalty=5.0, skip_penalty=5.0, stage_bias=None, enter_penalty=None):
    """ordered_viterbi as it was before back_penalty (forward only), kept verbatim to check the default is unchanged."""
    n_stages = probs.shape[1] - 1
    dummy = n_stages
    emit_class = np.array([dummy] + list(range(n_stages)) + [dummy])
    logp = np.log(np.clip(probs, 1e-6, 1.0))[:, emit_class]
    n = len(emit_class)
    if stage_bias is not None:
        logp = logp + np.r_[0.0, _per_stage(stage_bias, n_stages, "stage_bias")]
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    trans = np.full((n, n), -np.inf)
    trans[i == j] = 0.0
    fwd = j > i
    trans[fwd] = -(switch_penalty + skip_penalty * (j[fwd] - i[fwd] - 1))
    if enter_penalty is not None:
        enter = np.r_[0.0, _per_stage(enter_penalty, n_stages, "enter_penalty")]
        trans[fwd] -= enter[j[fwd]]
    T = len(logp)
    score = logp[0] + np.where(np.arange(n) <= 1, 0.0, -np.inf)
    back = np.zeros((T, n), dtype=np.int64)
    for t in range(1, T):
        cand = score[:, None] + trans
        back[t] = cand.argmax(0)
        score = cand.max(0) + logp[t]
    path = np.empty(T, dtype=np.int64)
    path[-1] = int(score.argmax())
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return emit_class[path]


def _probs(runs, n_stages, conf=0.9):
    """runs: [(class, frames)]; each frame puts `conf` on its class, the rest spread evenly."""
    rows = []
    for cls, k in runs:
        p = np.full(n_stages + 1, (1 - conf) / n_stages)
        p[cls] = conf
        rows += [p] * k
    return np.array(rows)


@pytest.mark.parametrize("seed", range(6))
def test_off_is_identical_to_forward_only(seed):
    rng = np.random.default_rng(seed)
    S = int(rng.integers(2, 7))
    probs = rng.dirichlet(np.full(S + 1, 0.3), size=int(rng.integers(5, 300)))
    kw = {"switch_penalty": float(rng.uniform(0, 10)), "skip_penalty": float(rng.uniform(0, 10))}
    if seed % 2:
        kw["stage_bias"] = rng.normal(0, 1, S + 1).tolist()
        kw["enter_penalty"] = rng.uniform(0, 5, S + 1).tolist()
    ref = _reference_viterbi(probs, **kw)
    assert np.array_equal(ordered_viterbi(probs, **kw), ref)
    assert np.array_equal(ordered_viterbi(probs, back_penalty=None, **kw), ref)
    assert np.array_equal(ordered_viterbi(probs, back_penalty=1e9, **kw), ref)      # too costly to use = off


def test_goes_back_on_strong_long_evidence():
    S = 5
    # stage 0, 1, 2, 3, then a long, confident return to stage 1 (failure), then 2 again (redo)
    probs = _probs([(0, 20), (1, 20), (2, 20), (3, 20), (1, 30), (2, 20)], S)
    off = ordered_viterbi(probs)
    assert (np.diff(off) >= 0).all()                                # forward only by default
    on = ordered_viterbi(probs, back_penalty=20.0)
    assert np.array_equal(on, np.repeat([0, 1, 2, 3, 1, 2], [20, 20, 20, 20, 30, 20]))


def test_done_can_go_back_into_a_stage():
    S = 3
    probs = _probs([(0, 15), (1, 15), (2, 15), (S, 15), (1, 30)], S)     # finished, then messed up
    on = ordered_viterbi(probs, back_penalty=20.0)
    assert np.array_equal(on, np.repeat([0, 1, 2, S, 1], 15 * np.array([1, 1, 1, 1, 2])))


def test_short_blip_does_not_flicker():
    S = 5
    # a 2-frame, moderately confident blip of stage 1 inside stage 2
    probs = _probs([(0, 20), (1, 20), (2, 15)], S)
    blip = _probs([(1, 2)], S, conf=0.6)
    probs = np.vstack([probs, blip, _probs([(2, 15), (3, 20)], S)])
    on = ordered_viterbi(probs, back_penalty=20.0)
    assert np.array_equal(on, ordered_viterbi(probs))
    assert (np.diff(on) >= 0).all()


def test_never_back_into_not_started():
    S = 4
    # stage 0, then a dummy stretch, then stage 0 again; done is made impossible (stage_bias on done only),
    # so the dummy stretch could only be decoded as "not started", which must stay unreachable once begun.
    probs = _probs([(S, 10), (0, 40), (S, 20), (0, 15)], S)
    bias = [0.0] * S + [-1e4]
    on = ordered_viterbi(probs, back_penalty=1.0, stage_bias=bias)
    assert (on[:10] == S).all()                                     # pre-start dummy still decoded at the start
    assert (on[10:] != S).all()
    # without the done ban the stretch is done, and stage 0 afterwards is one backward jump from done
    # (back_penalty >= skip_penalty, so single steps back through 3, 2, 1 are not cheaper)
    on = ordered_viterbi(probs, back_penalty=20.0)
    assert (on[50:70] == S).all() and (on[70:] == 0).all()


def test_eval_add_decoded_passes_back_penalty():
    from sarm_pipeline.evaluate import add_decoded
    S = 3
    probs = _probs([(0, 15), (1, 15), (2, 15), (0, 30)], S)
    df = pd.DataFrame({"episode_index": 7, "frame_index": np.arange(len(probs)),
                       **{f"p_ft_{k}": probs[:, k] for k in range(S + 1)},
                       **{f"p_alone_{k}": probs[:, k] for k in range(S + 1)}})
    dec = {"switch_penalty": 5.0, "skip_penalty": 5.0}
    off = add_decoded(df, dec)
    assert np.array_equal(off["stage_decoded"], ordered_viterbi(probs))
    assert np.array_equal(add_decoded(df, dec, None)["stage_decoded"], off["stage_decoded"])
    on = add_decoded(df, dec, 20.0)
    assert np.array_equal(on["stage_decoded"], ordered_viterbi(probs, back_penalty=20.0))
    assert (on["stage_decoded"].to_numpy()[-30:] == 0).all()
    assert np.array_equal(on["stage_alone_decoded"], on["stage_decoded"])


def test_config_value_is_per_stride1_frame():
    from sarm_pipeline.decode import back_penalty_per_frame
    from sarm_pipeline.evaluate import add_decoded
    assert back_penalty_per_frame(320, 5) == 64.0 and back_penalty_per_frame(320, 1) == 320.0
    assert back_penalty_per_frame(None, 5) is None
    S = 3
    probs = _probs([(0, 15), (1, 15), (2, 15), (0, 30)], S)
    df = pd.DataFrame({"episode_index": 3, "frame_index": 5 * np.arange(len(probs)),       # stride-5 predictions
                       **{f"p_ft_{k}": probs[:, k] for k in range(S + 1)},
                       **{f"p_alone_{k}": probs[:, k] for k in range(S + 1)}})
    dec = {"switch_penalty": 5.0, "skip_penalty": 5.0}
    on = add_decoded(df, dec, 100.0, stride=5)
    assert np.array_equal(on["stage_decoded"], ordered_viterbi(probs, back_penalty=20.0))
    # 30 frames of strong evidence (~3.6 log-prob each) beat the scaled 20 + switch
    assert (on["stage_decoded"].to_numpy()[-30:] == 0).all()
    huge = add_decoded(df, dec, 2000.0, stride=5)                                         # 400 per frame: stays
    assert np.array_equal(huge["stage_decoded"], ordered_viterbi(probs))


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), "abc", [1.0]])
def test_bad_back_penalty_raises(bad):
    from sarm_pipeline.evaluate import add_decoded
    with pytest.raises(ValueError):
        ordered_viterbi(_probs([(0, 5), (1, 5)], 2), back_penalty=bad)
    df = pd.DataFrame({"episode_index": 0, "frame_index": np.arange(3),
                       **{f"p_ft_{k}": [0.5] * 3 for k in range(2)}, **{f"p_alone_{k}": [0.5] * 3 for k in range(2)}})
    with pytest.raises(ValueError):
        add_decoded(df, {}, bad)


def test_back_penalty_strings_and_zero():
    from sarm_pipeline.decode import back_penalty_per_frame, check_back_penalty
    for off in (None, "none", "null", "None", "off", ""):
        assert check_back_penalty(off) is None
    assert check_back_penalty("20") == 20.0 and check_back_penalty(0) == 0.0
    with pytest.raises(ValueError):
        back_penalty_per_frame(20, 0)
    probs = _probs([(0, 10), (1, 10), (0, 10)], 2)
    assert np.array_equal(ordered_viterbi(probs, back_penalty="null"), ordered_viterbi(probs))
