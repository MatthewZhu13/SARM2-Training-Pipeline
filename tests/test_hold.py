"""Hold intervals (sarm_pipeline/hold.py): stage-aware progress stays flat while the robot is not folding. Classifier on
real Claude notes, interval building, labels, the converter's --hold, load_cache, the labeler's hold head, pseudo.py
and the metrics. Synthetic data except the note strings (copied from labels/vlm/claude_v5.frames.parquet)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from sarm_pipeline import episode_stage as es
from sarm_pipeline import pseudo
from sarm_pipeline.config import load_config
from sarm_pipeline.dataset import Cache, load_cache
from sarm_pipeline.evaluate import compute_metrics
from sarm_pipeline.hold import fold_stage_names, hold_scores, is_hold, note_holds, prob_holds
from sarm_pipeline.labels import episode_labels, stage_indices
from sarm_pipeline.vlm_label import segments_from_times

ROOT = Path(__file__).resolve().parents[1]
NAMES = list(load_config(str(ROOT / "configs/hqf_pilot.yaml"), []).stages.names)
FOLDS = fold_stage_names(NAMES)
FOLD_IDS = [NAMES.index(n) for n in FOLDS]
DUMMY = len(NAMES)
LENGTH = 1500
SPLIT = {"train": [1, 2], "val": [3], "test": [10, 11]}

spec = importlib.util.spec_from_file_location("claude_to_recipe", ROOT / "scripts/claude_to_recipe.py")
c2r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c2r)

HOLD_NOTES = ["Adjusting.", "Manipulating.", "Arm manipulating.", "Pressing", "Left arm adjusting left end",
              "Released, not square yet.", "Both arms reshaping.", "Shirt rotated, outline changing", "right arm retracts",
              "Left arm reaching left end", "waiting", "Same.", "smoothing", "strip adjusted", "right arm pulling away",
              "arms moving away", "adjusting fold", "Turning folded shirt", "strip, grippers at ends adjusting",
              "arms patting", "tidying the strip", "positioning, shirt unchanged", "right arm repositioning"]
ACTIVE_NOTES = ["Folding over.", "Strip", "Holding top edge", "Long strip formed", "Tucking.", "Bundle forming.",
                "Right arm lifts part, refolding.", "Folding/pressing", "folding/adjusting", "rotating/folding",
                "Shirt lifted/flipped", "Grippers grasp top edge corners.", "Left arm drags shirt, begins final fold.",
                "grippers grab strip ends, adjusting", "shirt being turned/folded", "manipulating, refolding",
                "right arm reaches bottom corner, touches", "Square folded outline, grippers on it", "", None,
                "pattern visible"]


def test_classifier_on_real_notes():
    assert [n for n in HOLD_NOTES if not is_hold(n)] == []
    assert [n for n in ACTIVE_NOTES if is_hold(n)] == []


def test_fold_stage_names():
    assert FOLDS == [NAMES[0], NAMES[2], NAMES[3], NAMES[4]] and "Slide t-shirt closer" not in FOLDS


SEG = [NAMES, [150, 360, 510, 930, 1110], [360, 510, 930, 1110, 1380]]   # touch 5 s, done 46 s


def _notes(hold_s: set[int], length_s: int = 50):
    return [s * 30 for s in range(length_s)], ["adjusting" if s in hold_s else "folding" for s in range(length_s)]


def test_note_holds_min_run_and_ends():
    f, n = _notes({20, 22, 23, 24})                       # second fold [17, 31) s: 20 alone, 22-24 a run
    assert note_holds(f, n, SEG, FOLDS) == [[660, 750]]   # from the first hold note to the next note (25 s)
    assert note_holds(f, n, SEG, FOLDS, min_run=1) == [[600, 630], [660, 750]]
    assert note_holds(f, n, SEG, FOLDS, min_run=4) == []


def test_note_holds_clipping_and_excluded_stages():
    # 0-4 s Not started (outside every stage), 12-16 s slide, 29-33 s across second -> third fold, 44-49 s past done
    f, n = _notes(set(range(0, 5)) | set(range(12, 17)) | set(range(29, 34)) | set(range(44, 50)))
    got = note_holds(f, n, SEG, FOLDS)
    assert got == [[870, 930], [930, 1020], [1320, 1380]]
    # run touching the stage end is clipped to it; a run split by the stage change needs min_run on each side
    f, n = _notes({30, 31, 32})
    assert note_holds(f, n, SEG, FOLDS) == [[930, 990]]
    f, n = _notes({36, 37})                               # 36 in third fold, 37 in final fold: 1 note each
    assert note_holds(f, n, SEG, FOLDS) == []


def test_prob_holds():
    stage = np.r_[np.full(100, 0), np.full(100, 1), np.full(100, 2)]
    p = np.zeros(300)
    p[10:80] = 0.9           # 70 frames in first fold: kept
    p[120:190] = 0.9         # slide: never
    p[195:230] = 0.9         # crosses slide -> second fold: only 200-230 (30 frames < 60) -> dropped
    p[240:255] = 0.4         # below threshold
    assert prob_holds(p, stage, FOLD_IDS) == [[10, 80]]
    assert prob_holds(p, stage, FOLD_IDS, min_run_s=1.0) == [[10, 80], [200, 230]]


def _original_labels(length, segments, alpha):
    """labels.episode_labels before holds (stage_aware), for the identity check."""
    names, starts, ends = segments
    ks = stage_indices(names, NAMES)
    prior = np.concatenate([[0.0], np.cumsum(alpha)[:-1]])
    progress = np.zeros(length, dtype=np.float64)
    held, cursor = 0.0, 0
    for k, s, e in sorted(zip(ks, starts, ends), key=lambda x: x[1]):
        s, e = max(s, cursor), min(e, length)
        progress[cursor:s] = held
        if e > s:
            progress[s:e] = prior[k] + alpha[k] * (np.arange(s, e) - s) / (e - s)
        held, cursor = prior[k] + alpha[k], max(cursor, e)
    progress[cursor:] = 1.0
    return progress.astype(np.float32)


ALPHA = np.array([0.25, 0.1, 0.3, 0.15, 0.2])


def test_episode_labels_without_hold_unchanged():
    for hold in (None, []):
        st, pr = episode_labels(LENGTH, SEG, NAMES, ALPHA, "stage_aware", hold=hold)
        np.testing.assert_array_equal(pr, _original_labels(LENGTH, SEG, ALPHA))
    np.testing.assert_array_equal(episode_labels(LENGTH, SEG, NAMES, ALPHA, "linear", hold=[[1200, 1300]])[1],
                                  episode_labels(LENGTH, SEG, NAMES, ALPHA, "linear")[1])


def test_episode_labels_flat_in_hold():
    hold = [[1170, 1380]]                                 # final fold [1110, 1380): active 1110-1170 only
    st, pr = episode_labels(LENGTH, SEG, NAMES, ALPHA, "stage_aware", hold=hold)
    st0, pr0 = episode_labels(LENGTH, SEG, NAMES, ALPHA, "stage_aware")
    np.testing.assert_array_equal(st, st0)                # stages untouched
    np.testing.assert_array_equal(pr[:1110], pr0[:1110])  # other stages untouched
    assert pr[1110] == pytest.approx(0.8)                 # stage start
    assert pr[1169] == pytest.approx(0.8 + 0.2 * 59 / 60)  # last active frame
    assert (pr[1170:1380] == pr[1170]).all() and pr[1170] == pytest.approx(1.0)   # stage end right after, flat
    assert (pr[1380:] == 1).all() and (np.diff(pr) >= 0).all()
    # hold in the middle: flat there, then rises again over the remaining active frames
    st, pr = episode_labels(LENGTH, SEG, NAMES, ALPHA, "stage_aware", hold=[[600, 750]])   # second fold [510, 930)
    assert (pr[600:750] == pr[600]).all() and pr[750] == pr[600]
    n_active = (930 - 510) - 150
    assert pr[600] == pytest.approx(0.35 + 0.3 * 90 / n_active) and pr[929] == pytest.approx(0.35 + 0.3 * 269 / 270)
    # a stage with no active frame falls back to time-linear
    st, pr = episode_labels(LENGTH, SEG, NAMES, ALPHA, "stage_aware", hold=[[930, 1110]])
    np.testing.assert_array_equal(pr[930:1110], pr0[930:1110])


def _frame_notes(data, hold_eps=("1", "10")):
    out = {}
    for k in (k for k in data if not k.startswith("_")):
        f = list(range(0, LENGTH, 30))
        notes = ["folding"] * len(f)
        if k in hold_eps:
            for s in (40, 41, 42, 43):                    # final fold (37-46 s): hold 40-44 s
                notes[s] = "Adjusting."
        out[k] = (f, notes)
    return out


def _input() -> dict:
    tm = {"1": [5.0, 12.0, 17.0, 31.0, 37.0, 46.0], "2": [0.0, 10.0, 15.0, 30.0, 36.0, 44.0],
          "3": [4.0, 11.0, 16.0, 28.0, 33.0, 40.0], "10": [6.0, 16.0, 21.0, 31.0, 37.0, 46.0],
          "11": [None, 3.0, 16.0, 32.0, 37.0, 39.0]}
    times = {k: {"start_s": next(s for s in v if s is not None), "stage_starts_s": v[:5], "done_s": v[5],
                 "length": LENGTH} for k, v in tm.items()}
    data = {"_meta": {"model": "m"}, "_status": {k: "ok" for k in tm}, "_errors": {}, "_times": times, "_usage": {}}
    data.update({k: segments_from_times(t, LENGTH, NAMES) for k, t in times.items()})
    return data


def test_converter_hold():
    data = _input()
    seed0, test0, done0, _ = c2r.convert(data, SPLIT, NAMES, not_started=True)
    seed, test, done, _ = c2r.convert(data, SPLIT, NAMES, not_started=True, frame_notes=_frame_notes(data))
    assert seed["_hold"] == {"1": [[1200, 1320]], "2": [], "3": []}
    assert test["_hold"] == {"10": [[1200, 1320]]}        # 11 skips a stage: unclear, not listed
    assert done == done0 and seed["_source"]["hold"] is True
    strip = lambda d: {k: v for k, v in d.items() if k not in ("_hold", "_hold_rule", "_source")}   # noqa: E731
    assert strip(seed) == strip(seed0) and strip(test) == strip(test0)
    assert "_hold" not in seed0 and "_hold" not in test0 and "hold" not in seed0["_source"]
    notes = _frame_notes(data)
    del notes["10"]
    with pytest.raises(ValueError, match="notes"):
        c2r.convert(data, SPLIT, NAMES, frame_notes=notes)


@pytest.mark.skipif(not (ROOT / "labels/vlm/claude_v5.frames.parquet").exists(), reason="Claude v5 labels not here")
def test_converter_v5_files_unchanged_and_v5h(tmp_path, monkeypatch, capsys):
    """Without --hold the v5 files come out byte-identical to the ones in labels/; with --hold only `_hold` is added."""
    monkeypatch.chdir(ROOT)
    c2r.main(["labels/vlm/claude_v5.json", "--tag", "v5", "--not-started", "--out-dir", str(tmp_path)])
    for k in ("seed", "test", "done"):
        assert (tmp_path / f"claude_{k}_v5.json").read_bytes() == (ROOT / f"labels/claude_{k}_v5.json").read_bytes()
    c2r.main(["labels/vlm/claude_v5.json", "--tag", "v5h", "--not-started", "--hold", "--out-dir", str(tmp_path)])
    for k in ("seed", "test"):
        new = json.loads((tmp_path / f"claude_{k}_v5h.json").read_text())
        old = json.loads((ROOT / f"labels/claude_{k}_v5.json").read_text())
        hold = new.pop("_hold")
        assert set(hold) == {e for e, v in old.items() if not e.startswith("_") and not v_unclear(v)}
        new.pop("_hold_rule"), new["_source"].pop("hold")
        assert new == old
    assert "hold (seed):" in capsys.readouterr().out


def v_unclear(v):
    return isinstance(v, dict) and v.get("unclear")


def _cache_dir(tmp_path, segs: dict) -> Path:
    d = tmp_path / "cache"
    d.mkdir()
    rng = np.random.default_rng(0)
    pd.DataFrame({"episode_index": [1, 2], "length": LENGTH, "row_start": [0, LENGTH]}).to_parquet(d / "index.parquet")
    (d / "segments.json").write_text(json.dumps(segs))
    torch.save({"stage_names": NAMES + ["dummy"], "stage_emb": torch.randn(DUMMY + 1, 8), "task_emb": torch.randn(8)},
               d / "text.pt")
    np.save(d / "state.npy", rng.normal(size=(2 * LENGTH, 4)).astype(np.float32))
    np.save(d / "emb_top.npy", rng.normal(size=(2 * LENGTH, 8)).astype(np.float16))
    return d


def test_load_cache_reads_hold(tmp_path):
    d = _cache_dir(tmp_path, {"1": SEG, "2": SEG})
    plain, with_hold = tmp_path / "plain.json", tmp_path / "hold.json"
    plain.write_text(json.dumps({"_notes": "x", "1": SEG, "2": SEG}))
    with_hold.write_text(json.dumps({"_notes": "x", "_hold": {"1": [[1170, 1380]]}, "1": SEG, "2": SEG}))
    c0 = load_cache(d, ["top"], NAMES, "stage_aware", [1, 2], segments_override=str(plain))
    c = load_cache(d, ["top"], NAMES, "stage_aware", [1, 2], segments_override=str(with_hold))
    assert c0.hold is None
    np.testing.assert_array_equal(c.stage, c0.stage)
    np.testing.assert_array_equal(c.progress[LENGTH:], c0.progress[LENGTH:])           # episode 2: not listed
    assert (c.progress[1170:1380] == c.progress[1170]).all() and c.progress[1170] == pytest.approx(1.0)
    assert (c.hold[1170:1380] == 1).all() and (c.hold[:1170] == 0).all() and (c.hold[LENGTH:] == -1).all()


def _small_cache(hold: bool) -> Cache:
    lengths = (300, 240, 270)
    rng = np.random.default_rng(0)
    n = sum(lengths)
    starts = np.r_[0, np.cumsum(lengths)[:-1]].tolist()
    stage = np.concatenate([np.minimum(np.arange(L) * 6 // L, 5) for L in lengths]).astype(np.int64)
    emb = {c: rng.normal(size=(n, 8)).astype(np.float16) for c in ("left", "right", "top")}
    h = None
    if hold:
        h = np.zeros(n, dtype=np.int8)
        h[100:160] = 1
        h[300 + 240:] = -1                       # episode 2 not labeled
    return Cache([0, 1, 2], dict(zip([0, 1, 2], lengths)), dict(zip([0, 1, 2], starts)), emb,
                 rng.normal(size=(n, 4)).astype(np.float32), stage, np.zeros(n, np.float32), NAMES + ["dummy"],
                 torch.randn(6, 8), torch.randn(8), np.zeros(4), np.ones(4), np.ones(5) / 5, h)


def _cfg(tmp_path):
    return load_config(str(ROOT / "configs/hqf_pilot.yaml"),
                       ["episode_stage.epochs=2", "episode_stage.hidden=8", "episode_stage.batch_episodes=2",
                        f"output_dir={tmp_path}"])


def test_labeler_hold_head_on_off(tmp_path):
    cfg = _cfg(tmp_path)
    dev = torch.device("cpu")
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    off = es._fit(cfg, es._episode_data(_small_cache(False), cfg), 6, [0, 1], [2], tmp_path / "a", dev)
    on_data = es._episode_data(_small_cache(True), cfg)
    on = es._fit(cfg, on_data, 6, [0, 1], [2], tmp_path / "b", dev)
    assert off.hold is None and not any(k.startswith("hold.") for k in off.state_dict())
    assert on.hold is not None and {k for k in on.state_dict() if k.startswith("hold.")} == {"hold.1.weight",
                                                                                          "hold.1.bias"}
    # the head is created after the other layers: same initialization of everything else
    torch.manual_seed(1)
    m0 = es.EpisodeStageModel(on_data.dim, 6, 8, 2, 0.3)
    torch.manual_seed(1)
    m1 = es.EpisodeStageModel(on_data.dim, 6, 8, 2, 0.3, hold=True)
    for k, v in m0.state_dict().items():
        assert torch.equal(v, m1.state_dict()[k])
    x = torch.randn(2, 7, on_data.dim)
    m1.eval()
    logits, hl = m1.forward_hold(x, torch.tensor([7, 5]))
    assert logits.shape == (2, 7, 6) and hl.shape == (2, 7)
    sub = int(cfg.episode_stage.subsample)
    p_off = es.predict_episodes(off, es._episode_data(_small_cache(False), cfg), [2], sub, es._decode_kw(cfg), dev)
    p_on = es.predict_episodes(on, on_data, [2], sub, es._decode_kw(cfg), dev)
    assert "p_hold" not in p_off and p_on["p_hold"].between(0, 1).all() and len(p_on) == 270
    t = es.hold_loss(torch.zeros(2, 3), [np.array([1, 0, -1], np.int8), np.array([-1], np.int8)])
    assert t.item() == pytest.approx(np.log(2))
    assert es.hold_loss(torch.zeros(1, 2), [np.array([-1, -1], np.int8)]).item() == 0


def test_ensemble_predict_averages_p_hold(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    c = _small_cache(True)
    monkeypatch.setattr(es, "setup", lambda cfg: (torch.device("cpu"), {"test": [2]}, c))
    data = es._episode_data(c, cfg)
    for name, seed in (("r0", 0), ("r1", 1)):
        torch.manual_seed(seed)
        m = es.EpisodeStageModel(data.dim, 6, 8, 2, 0.3, hold=True)
        (tmp_path / name / "episode_stage").mkdir(parents=True)
        torch.save({"model": m.state_dict()}, tmp_path / name / "episode_stage" / "best.pt")
    p = es.ensemble_predict(cfg, ["r0", "r1"], "test")
    p0 = es.ensemble_predict(cfg, ["r0"], "test")
    p1 = es.ensemble_predict(cfg, ["r1"], "test")
    np.testing.assert_allclose(p["p_hold"], (p0["p_hold"] + p1["p_hold"]) / 2, rtol=1e-5)
    torch.manual_seed(2)
    (tmp_path / "r2" / "episode_stage").mkdir(parents=True)
    torch.save({"model": es.EpisodeStageModel(data.dim, 6, 8, 2, 0.3).state_dict()},
               tmp_path / "r2" / "episode_stage" / "best.pt")
    assert "p_hold" not in es.ensemble_predict(cfg, ["r2"], "test")
    with pytest.raises(ValueError, match="hold head"):
        es.ensemble_predict(cfg, ["r0", "r2"], "test")


def _run_pseudo(tmp_path, monkeypatch, seed: dict, test: dict, with_p_hold: bool):
    d = tmp_path / "cache"
    d.mkdir(exist_ok=True)
    pd.DataFrame({"episode_index": [1, 2, 3, 5, 10], "length": LENGTH}).to_parquet(d / "index.parquet")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(json.dumps({"cache_dir": str(d), "stages": {"names": NAMES}, "split": {"file": "x"}}))
    f = np.arange(LENGTH)
    pred = pd.DataFrame({"episode_index": np.repeat([1, 5], LENGTH), "frame_index": np.tile(f, 2),
                         "stage_decoded": np.tile(np.minimum(f // 280, 5), 2)})
    if with_p_hold:   # episode 5: 90 frames of hold in the final fold (1120-1210), 30 in the third fold (too short)
        pred["p_hold"] = 0.1
        pred.loc[(pred.episode_index == 5) & pred.frame_index.between(1120, 1209), "p_hold"] = 0.8
        pred.loc[(pred.episode_index == 5) & pred.frame_index.between(900, 929), "p_hold"] = 0.8
    monkeypatch.setattr(pseudo, "ensemble_predict", lambda cfg, runs, split: pred if split == "train" else pred[:0])
    paths = {k: tmp_path / f"{k}.json" for k in ("seed", "test", "out", "all")}
    paths["seed"].write_text(json.dumps(seed))
    paths["test"].write_text(json.dumps(test))
    monkeypatch.setattr(sys, "argv", ["pseudo", "--config", str(cfg), "--runs", "a", "--hand", str(paths["seed"]),
                                      "--gold", str(paths["test"]), "--out", str(paths["out"]),
                                      "--out-all", str(paths["all"])])
    pseudo.main()
    return json.loads(paths["out"].read_text()), json.loads(paths["all"].read_text())


def test_pseudo_writes_hold(tmp_path, monkeypatch):
    data = _input()
    seed, test, _, _ = c2r.convert(data, SPLIT, NAMES, not_started=True, frame_notes=_frame_notes(data))
    out, lab = _run_pseudo(tmp_path, monkeypatch, seed, test, True)
    want = {"1": [[1200, 1320]], "2": [], "3": [], "5": [[1120, 1210]]}     # seeds keep Claude's; 5 from p_hold
    assert out["_hold"] == want
    assert lab["_hold"] == {**want, "10": [[1200, 1320]]}                    # test episode: Claude's, eval only
    out0, lab0 = _run_pseudo(tmp_path, monkeypatch, seed, test, False)       # runs without a hold head
    assert "_hold" not in out0 and "_hold" not in lab0
    assert {k: v for k, v in lab.items() if k != "_hold"} == lab0


def test_eval_hold_metrics():
    f = np.arange(0, 1500)
    stage = np.minimum(f // 300, 4)
    label = np.minimum(f / 1200, 1.0)
    hold = np.zeros(1500, dtype=np.int8)
    hold[1300:1400] = 1                                     # final fold [1200, 1500): active 1200-1300, 1400-1500
    pred = label.copy()
    pred[1300:1400] = np.linspace(0.9, 0.95, 100)           # rises 0.05 over 99 frames held
    preds = pd.DataFrame({"episode_index": 1, "frame_index": f, "stage_label": stage, "progress_label": label,
                          "progress_pred": pred, "progress_oracle": pred, "stage_pred": stage, "hold_label": hold})
    m = compute_metrics(preds, NAMES + ["dummy"], fps=30, stride=1)
    assert m["progress"]["rise_in_hold"] == pytest.approx(0.05 / (99 / 30))
    assert m["progress"]["hold_intervals"] == 1
    assert m["progress"]["at_last_active"] == pytest.approx(1.0)
    m0 = compute_metrics(preds.drop(columns="hold_label"), NAMES + ["dummy"], fps=30, stride=1)
    assert "rise_in_hold" not in m0["progress"]
    assert {k: v for k, v in m["progress"].items() if k in m0["progress"]} == m0["progress"]


def test_hold_scores():
    f = np.arange(600)
    gold = np.where(f < 300, 2, 3)
    p = np.zeros(600)
    p[100:200] = 0.9                                         # matches the reference hold
    p[400:420] = 0.9                                         # 20 frames: per-frame hold, too short for an interval
    preds = pd.DataFrame({"episode_index": 7, "frame_index": f, "gold": gold, "stage_decoded": gold, "p_hold": p})
    h = hold_scores(preds, {"7": [[100, 200]]}, FOLD_IDS)
    assert h["episodes"] == 1 and h["ref_hold_frac"] == pytest.approx(100 / 600)
    assert h["intervals"]["f1"] == 1.0 and h["per_frame"]["precision"] == pytest.approx(100 / 120)
    assert hold_scores(preds, {"8": []}, FOLD_IDS) is None
