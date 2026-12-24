"""Not-started period (scripts/claude_to_recipe.py --not-started): the first stage starts at Claude's first touch, the
frames before it are the dummy class with progress 0, and every reader in the recipe handles that. Synthetic data."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from sarm_pipeline import pseudo, smoothness
from sarm_pipeline.config import load_config
from sarm_pipeline.dataset import load_cache
from sarm_pipeline.decode import ordered_viterbi
from sarm_pipeline.episode_stage import predictions_to_segments
from sarm_pipeline.evaluate import compute_metrics
from sarm_pipeline.gold import corrected_labels
from sarm_pipeline.labeler_score import score_predictions
from sarm_pipeline.labels import episode_labels
from sarm_pipeline.vlm_label import segments_from_times

ROOT = Path(__file__).resolve().parents[1]
NAMES = list(load_config(str(ROOT / "configs/hqf_pilot.yaml"), []).stages.names)
DUMMY = len(NAMES)
SPLIT = {"train": [1, 2], "val": [3], "test": [10, 11]}
LENGTH = 1500

spec = importlib.util.spec_from_file_location("claude_to_recipe", ROOT / "scripts/claude_to_recipe.py")
c2r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c2r)


def _input() -> dict:
    """1: touch at 5 s; 2: touch at 0 s; 3: touch at 4 s; 10: touch at 6 s; 11: first fold skipped, slide at 3 s."""
    tm = {"1": [5.0, 12.0, 17.0, 31.0, 37.0, 46.0], "2": [0.0, 10.0, 15.0, 30.0, 36.0, 44.0],
          "3": [4.0, 11.0, 16.0, 28.0, 33.0, 40.0], "10": [6.0, 16.0, 21.0, 31.0, 36.0, 42.0],
          "11": [None, 3.0, 16.0, 32.0, 37.0, 39.0]}
    times = {k: {"start_s": next(s for s in v if s is not None), "stage_starts_s": v[:5], "done_s": v[5],
                 "length": LENGTH} for k, v in tm.items()}
    data = {"_meta": {"model": "m"}, "_status": {k: "ok" for k in tm}, "_errors": {}, "_times": times, "_usage": {}}
    data.update({k: segments_from_times(t, LENGTH, NAMES) for k, t in times.items()})
    return data


def test_converter_not_started():
    data = _input()
    seed0, test0, done0, _ = c2r.convert(data, SPLIT, NAMES)
    seed, test, done, _ = c2r.convert(data, SPLIT, NAMES, not_started=True)
    assert seed0["1"][1][0] == 0 and "not_started" not in seed0["_source"]          # default: first stage from 0
    assert seed["1"] == [NAMES, [150, 360, 510, 930, 1110], [360, 510, 930, 1110, 1380]]
    assert seed["2"] == seed0["2"]                                                   # touch at 0 s: no change
    assert seed["3"][1][0] == 120 and seed["3"][1][1:] == seed0["3"][1][1:] and seed["3"][2] == seed0["3"][2]
    assert test["10"]["stages_s"] == [[6, 16], [16, 21], [21, 31], [31, 36], [36, 42]]
    assert test0["10"]["stages_s"][0] == [0, 16]
    assert test["11"]["stages_s"][:2] == [[3, 3], [3, 16]] and test["11"]["skipped"] == [NAMES[0]]
    assert done["done_s"] == done0["done_s"]
    assert seed["_source"]["not_started"] is True and test["_source"]["not_started"] is True
    assert "Not started" in seed["_protocol"] and "Not started" in test["_protocol"]
    assert "Not started" not in seed0["_protocol"]

    bad = _input()
    bad["_times"]["1"]["start_s"] = 13.0                                             # past the first stage's end
    with pytest.raises(ValueError, match="first touch"):
        c2r.convert(bad, SPLIT, NAMES, not_started=True)
    bad["_times"]["1"]["start_s"] = None
    with pytest.raises(ValueError, match="start_s"):
        c2r.convert(bad, SPLIT, NAMES, not_started=True)
    c2r.convert(bad, SPLIT, NAMES)                                                   # default never reads start_s


def test_main_not_started_flag(tmp_path, capsys):
    cfg = tmp_path / "cfg.yaml"
    (tmp_path / "split.json").write_text(json.dumps(SPLIT))
    cfg.write_text(json.dumps({"stages": {"names": NAMES}, "split": {"file": str(tmp_path / "split.json")}}))
    (tmp_path / "in.json").write_text(json.dumps(_input()))
    c2r.main([str(tmp_path / "in.json"), "--tag", "ns", "--config", str(cfg), "--out-dir", str(tmp_path),
              "--not-started"])
    seed = json.loads((tmp_path / "claude_seed_ns.json").read_text())
    assert seed["1"][1][0] == 150
    out = capsys.readouterr().out
    assert "not started (s, seed + usable test episodes): n 4, median 4.5, max 6, zero 1" in out   # 11 skips: excluded


def _cache_dir(tmp_path, segs: dict, n_ep: int = 2) -> Path:
    """A minimal embedding cache (index, segments.json, text.pt, state, one camera) with `segs` as dataset labels."""
    d = tmp_path / "cache"
    d.mkdir()
    rng = np.random.default_rng(0)
    pd.DataFrame({"episode_index": list(range(1, n_ep + 1)), "length": LENGTH,
                  "row_start": [i * LENGTH for i in range(n_ep)]}).to_parquet(d / "index.parquet")
    (d / "segments.json").write_text(json.dumps(segs))
    torch.save({"stage_names": NAMES + ["dummy"], "stage_emb": torch.randn(DUMMY + 1, 8), "task_emb": torch.randn(8)},
               d / "text.pt")
    np.save(d / "state.npy", rng.normal(size=(LENGTH * n_ep, 4)).astype(np.float32))
    np.save(d / "emb_top.npy", rng.normal(size=(LENGTH * n_ep, 8)).astype(np.float16))
    return d


def test_training_labels_are_dummy_and_zero_before_first_touch(tmp_path):
    """load_cache with the --not-started seed file as segments_override (what the stage labeler and SARM2 train on):
    frames before the first touch are dummy with progress 0; the old frame-0 labels are unchanged."""
    data = _input()
    seed0, _, _, _ = c2r.convert(data, SPLIT, NAMES)
    seed, _, _, _ = c2r.convert(data, SPLIT, NAMES, not_started=True)
    d = _cache_dir(tmp_path, {"1": seed0["1"], "2": seed0["2"]})
    over = tmp_path / "seed.json"
    over.write_text(json.dumps(seed))
    c = load_cache(d, ["top"], NAMES, "stage_aware", [1, 2], segments_override=str(over))
    c0 = load_cache(d, ["top"], NAMES, "stage_aware", [1, 2])
    st, pr = c.stage[:LENGTH], c.progress[:LENGTH]
    assert (st[:150] == DUMMY).all() and (pr[:150] == 0).all() and st[150] == 0
    assert (st[1380:] == DUMMY).all() and (pr[1380:] == 1).all()
    assert (np.diff(pr) >= 0).all() and pr[151] > 0
    np.testing.assert_array_equal(st[150:], c0.stage[150:LENGTH])                    # only the prefix changes
    assert c0.stage[0] == 0 and c0.progress[0] == 0                                  # old: first fold from frame 0
    np.testing.assert_array_equal(c.stage[LENGTH:], c0.stage[LENGTH:])               # ep 2: touch at 0 s


def test_test_reference_counts_not_started_as_dummy():
    """claude_test file -> pseudo.gold_segments (SARM2 eval labels) and gold.corrected_labels (eval_task_end,
    labeler_score): dummy before the first touch, in both."""
    data = _input()
    _, test, _, _ = c2r.convert(data, SPLIT, NAMES, not_started=True)
    segs = pseudo.gold_segments(test, {10: LENGTH, 11: LENGTH}, NAMES)
    assert segs[10][1][0] == 180
    alpha = np.full(len(NAMES), 1 / len(NAMES))
    st, pr = episode_labels(LENGTH, segs[10], NAMES, alpha, "stage_aware")
    assert (st[:180] == DUMMY).all() and (pr[:180] == 0).all() and st[180] == 0
    preds = pd.DataFrame({"episode_index": 10, "frame_index": np.arange(LENGTH), "stage_label": 0, "stage_decoded": 0})
    kept, _ = corrected_labels(preds, test)
    np.testing.assert_array_equal(kept["gold"].to_numpy(), st)


def test_decoder_outputs_a_pre_start_run_and_segments_start_there():
    truth = np.r_[np.full(12, DUMMY), np.repeat(np.arange(DUMMY), 20), np.full(15, DUMMY)]
    probs = np.full((len(truth), DUMMY + 1), 0.4 / DUMMY)
    probs[np.arange(len(truth)), truth] = 0.6
    out = ordered_viterbi(probs)
    np.testing.assert_array_equal(out, truth)                       # dummy before, stages, dummy after
    # the done bias (labeler option, e.g. 1) moves only the end, never the pre-start run
    amb = probs.copy()
    amb[107:112, 4], amb[107:112, DUMMY] = 0.45, 0.40              # ambiguous end of the final fold
    assert (ordered_viterbi(amb)[107:112] == 4).all()
    biased = ordered_viterbi(amb, stage_bias=[0, 0, 0, 0, 0, 1.0])
    assert (biased[:12] == DUMMY).all() and biased[12] == 0 and (biased[107:] == DUMMY).all()
    preds = pd.DataFrame({"episode_index": 7, "frame_index": np.arange(len(out)), "stage_decoded": out})
    seg = predictions_to_segments(preds, NAMES)[7]
    assert seg[1][0] == 12 and seg[2][-1] == 112 and seg[0] == NAMES


def test_scoring_counts_pre_start_frames():
    gold = {"1": {"stages_s": [[5, 10], [10, 20], [20, 30], [30, 40], [40, 50]]}}
    f = np.arange(60 * 30)
    good = np.full(len(f), DUMMY)
    for k, s in enumerate([5, 10, 20, 30, 40]):
        good[f >= s * 30] = k
    good[f >= 50 * 30] = DUMMY
    early = good.copy()
    early[:150] = 0                                                # no pre-start: first fold from frame 0
    mk = lambda s: pd.DataFrame({"episode_index": 1, "frame_index": f, "stage_label": 0, "stage_decoded": s})
    r = score_predictions(mk(good), gold, {1: 50})
    assert r["acc"] == 1.0 and r["start_first_med_s"] == 0.0
    r = score_predictions(mk(early), gold, {1: 50})
    assert r["acc"] == pytest.approx(1 - 150 / len(f)) and r["start_first_med_s"] == -5.0


def test_evaluate_reports_progress_before_start():
    f = np.arange(0, 600, 3)
    label = np.where(f < 90, DUMMY, np.where(f < 500, 0, DUMMY))
    base = pd.DataFrame({"episode_index": 1, "frame_index": f, "stage_label": label, "stage_pred": label,
                         "progress_label": np.where(f < 90, 0.0, 0.5), "progress_pred": np.where(f < 90, 0.1, 0.5),
                         "progress_oracle": 0.5})
    m = compute_metrics(base, NAMES + ["dummy"], fps=30, stride=3)
    assert m["progress"]["before_start"] == {"frames": 30, "mean_pred": pytest.approx(0.1), "mae": pytest.approx(0.1)}
    old = base.assign(stage_label=np.where(f < 500, 0, DUMMY))     # labels from frame 0: no key, as before
    assert "before_start" not in compute_metrics(old, NAMES + ["dummy"], fps=30, stride=3)["progress"]


def test_smoothness_idle_counts_from_first_touch():
    """A 20 s wait before the first touch flags idle with frame-0 labels but not with a Not-started period."""
    rng = np.random.default_rng(0)
    n = 60 * 30
    top = rng.normal(size=(n, 8)).astype(np.float32)
    top[:20 * 30] = top[0]                                        # scene unchanged for the first 20 s
    state = rng.normal(size=(n, 16)).astype(np.float32)
    kw = dict(n_stages=5, joint_dims=list(range(7)), gripper_dims=[7, 15])
    old = {0: 0.0, 1: 25 * 30.0, 2: 30 * 30.0, 3: 40 * 30.0, 4: 50 * 30.0}
    late = {**old, 0: 20 * 30.0}
    a = smoothness.episode_signals(1, n, old, top, state, **kw)
    b = smoothness.episode_signals(1, n, late, top, state, **kw)
    assert a["idle_s"] >= 18 and a["idle_at_s"] == 0
    assert b["idle_s"] < 5
    assert a["durations"][0] == 25 and b["durations"][0] == 5
