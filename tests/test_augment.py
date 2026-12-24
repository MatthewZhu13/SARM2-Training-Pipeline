"""scripts/augment_episode.py: the "stress" edit plan (segment order, right-answer rows, frozen / ping-pong / reverse
indices, never reaching the end) and its metrics. Synthetic labels only."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sarm_pipeline.config import load_config
from sarm_pipeline.labels import episode_labels

ROOT = Path(__file__).resolve().parents[1]
NAMES = list(load_config(str(ROOT / "configs/hqf_pilot.yaml"), []).stages.names)
NAMES_V6 = list(load_config(str(ROOT / "configs/hqf_v6.yaml"), []).stages.names)

spec = importlib.util.spec_from_file_location("augment_episode", ROOT / "scripts/augment_episode.py")
aug = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aug)

# not started 0-60, first fold 60-300, slide 300-400, 2nd 400-900, 3rd 900-1100, final 1100-1500, done 1500-1600
SEGS = [NAMES, [60, 300, 400, 900, 1100], [300, 400, 900, 1100, 1500]]
LENGTH, DUMMY = 1600, len(NAMES)
MID2, E2, S3, E3, S4, E4 = 650, 900, 900, 1100, 1100, 1500
IDS = aug.plan_stage_ids(NAMES + ["dummy"])


def _stage():
    st, _ = episode_labels(LENGTH, SEGS, NAMES, np.full(5, 0.2), "stage_aware")
    return st


def _plan(holds, seed=0):
    return aug.build_plan(_stage(), holds, IDS, np.random.default_rng(seed))


def _seg(segs, kind):
    return next(s for s in segs if s["kind"] == kind)


def test_stage_ids():
    assert IDS == {"second": 2, "third": 3, "final": 4}
    assert aug.plan_stage_ids(NAMES_V6 + ["dummy"]) == {"second": 2, "third": 3, "final": 4}   # finishing is no fold
    with pytest.raises(ValueError):
        aug.plan_stage_ids(NAMES[:3])


def test_ping_pong():
    assert aug.ping_pong(10, 4).tolist() == [10, 11, 12, 13, 12, 11, 10, 11, 12, 13]


def test_plan_order_and_rows():
    shown, truth, segs = _plan([[700, 820]])          # a 4 s hold in the 2nd fold, after its middle
    assert [s["kind"] for s in segs] == ["play", "frozen_pause", "play", "motion_pause", "play", "play",
                                         "regression", "redo", "play", "failure"]
    assert [s["name"] for s in segs][2:6] == ["play 2nd fold", "real-motion pause (hold ping-pong)",
                                              "play 2nd fold (after the pause)", "play 3rd fold"]
    assert len(shown) == len(truth) == segs[-1]["end"]
    assert segs[0]["start"] == 0 and all(a["end"] == b["start"] for a, b in zip(segs, segs[1:]))
    assert [s["index"] for s in segs] == list(range(1, len(segs) + 1))

    play0 = segs[0]
    assert shown[play0["start"]:play0["end"]].tolist() == list(range(MID2))
    fr = _seg(segs, "frozen_pause")
    assert fr["end"] - fr["start"] == 180 and fr["frozen_frame"] == MID2
    assert (truth[fr["start"]:fr["end"]] == MID2).all()
    assert (np.abs(shown[fr["start"]:fr["end"]] - MID2) <= aug.JITTER).all()
    assert len(set(shown[fr["start"]:fr["end"]].tolist())) > 1           # jitter, not one identical frame
    outside = np.ones(len(shown), bool)
    outside[fr["start"]:fr["end"]] = False
    assert (truth[outside] == shown[outside]).all()                     # right answer = the frame shown

    mp = _seg(segs, "motion_pause")
    assert mp["source"] == "claude_hold" and mp["window"] == [700, 790]  # capped at 3 s
    assert shown[mp["start"]:mp["end"]].tolist() == aug.ping_pong(700, 90).tolist()
    assert shown[mp["start"] - 1] == 699 and shown[mp["end"]] == 790    # spliced in where the hold happens

    rg = _seg(segs, "regression")
    r = shown[rg["start"]:rg["end"]]
    assert r[0] == E3 - 2 and r[-1] == S3 and (np.diff(r) == -1).all()
    assert shown[rg["start"] - 1] == E3 - 1                             # right after the 3rd fold played
    rd = _seg(segs, "redo")
    assert shown[rd["start"]:rd["end"]].tolist() == list(range(S3 + 1, E3))
    fin = segs[-2]
    assert shown[fin["start"]:fin["end"]].tolist() == list(range(E3, (S4 + E4) // 2))
    fl = _seg(segs, "failure")
    assert shown[fl["start"]:fl["end"]].tolist() == list(range(MID2, MID2 + 150))
    assert fl is segs[-1]


def test_never_finishes():
    st = _stage()
    _, prog = episode_labels(LENGTH, SEGS, NAMES, np.full(5, 0.2), "stage_aware")
    shown, truth, segs = _plan([[700, 820]])
    assert shown.max() < E4 and truth.max() < E4                       # never the final fold's end, never done
    assert not (st[truth[60:]] == DUMMY).any()
    assert prog[truth].max() < 1.0
    assert prog[truth[-1]] < 0.7                                         # ends well below 1


def test_pause_choice():
    # a 2nd-fold hold beats a 3rd-fold one; one before the frozen frame or shorter than 2 s is ignored
    _, _, segs = _plan([[500, 640], [700, 760], [950, 1040]])
    assert _seg(segs, "motion_pause")["window"] == [700, 760]
    _, _, segs = _plan([[500, 640], [700, 740], [950, 1040]])
    mp = _seg(segs, "motion_pause")
    assert mp["window"] == [950, 1040] and mp["source"] == "claude_hold"
    names = [s["name"] for s in segs]
    assert names[2:6] == ["play 2nd fold", "play 3rd fold", "real-motion pause (hold ping-pong)",
                          "play 3rd fold (after the pause)"]
    # none usable: the last 2.5 s of the 2nd fold
    shown, _, segs = _plan([[500, 640], [700, 740]])
    mp = _seg(segs, "motion_pause")
    assert mp["source"] == "fallback_end_of_2nd_fold" and mp["window"] == [E2 - 75, E2]
    assert shown[mp["end"]] == S3
    # a hold crossing the frozen frame is clipped to after it
    _, _, segs = _plan([[600, 800]])
    assert _seg(segs, "motion_pause")["window"] == [MID2 + 1, MID2 + 91]


def test_missing_stage():
    segs = [NAMES[:3] + NAMES[4:], [60, 300, 400, 1100], [300, 400, 1100, 1500]]   # no 3rd fold
    st, _ = episode_labels(LENGTH, segs, NAMES, np.full(5, 0.2), "stage_aware")
    with pytest.raises(ValueError):
        aug.build_plan(st, [], IDS, np.random.default_rng(0))


def _preds(shown, truth, model, stride=5):
    st, prog = episode_labels(LENGTH, SEGS, NAMES, np.full(5, 0.2), "stage_aware", hold=[[700, 820]])
    f = np.arange(0, len(shown), stride)
    lab = prog[truth[f]]
    return pd.DataFrame({"episode_index": 1, "frame_index": f, "progress_label": lab, "stage_label": st[truth[f]],
                         "progress_pred": model(f, lab), "stage_pred": st[truth[f]], "stage_decoded": st[truth[f]]})


def test_metrics_perfect_and_clock():
    shown, truth, segs = _plan([[700, 820]])
    m = aug.plan_metrics(_preds(shown, truth, lambda f, lab: lab), segs, DUMMY)
    for k in ("frozen_pause", "motion_pause", "regression", "failure_jump", "final_progress"):
        assert m[k]["error"] == 0
    assert m["frozen_pause"]["right"] == 0 and m["motion_pause"]["right"] == 0     # hold labels: flat
    assert m["regression"]["right"] < -0.15 and m["failure_jump"]["right"] < -0.2
    assert m["progress_mae"] == 0 and m["stage_accuracy"]["decoded"] == 1.0
    assert m["stays_below_1"] and not m["called_done"]["decoded"] and m["called_done"]["per_frame_s"] == 0
    # a clock (progress = elapsed time) rises in both pauses and never drops
    clock = aug.plan_metrics(_preds(shown, truth, lambda f, lab: f / len(shown)), segs, DUMMY)
    assert clock["frozen_pause"]["pred"] > 0.05 and clock["motion_pause"]["pred"] > 0.05
    assert clock["regression"]["pred"] > 0 and clock["failure_jump"]["pred"] > -0.01
    s = aug.summarize({1: m, 2: clock})
    assert s["episodes"] == 2 and s["episodes_done_decoded"] == 0
