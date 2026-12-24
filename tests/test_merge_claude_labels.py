"""scripts/merge_claude_labels.py: merging label-claude outputs and the strict done-note rule. Synthetic data only."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sarm_pipeline.config import load_config
from sarm_pipeline.vlm_label import option_times, segments_from_times

ROOT = Path(__file__).resolve().parents[1]
NAMES = list(load_config(str(ROOT / "configs/hqf_pilot.yaml"), []).stages.names)
STAGES = ["Not started", *NAMES, "Done"]
FINAL, DONE = NAMES[-1], "Done"
SPLIT = {"train": [1, 2], "val": [3, 4], "test": [10, 11, 12, 13]}


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mcl = _load("merge_claude_labels", "scripts/merge_claude_labels.py")
c2r = _load("claude_to_recipe", "scripts/claude_to_recipe.py")


def _episode(classes, notes=None):
    """Per-frame decoded class (index into STAGES) at 1 fps -> (segments, _times, frame rows)."""
    cls = np.array(classes)
    times = [float(t) for t in range(len(cls))]
    notes = notes or {}
    length = len(cls) * 30 + 12
    tm = {**option_times(times, cls, len(NAMES)), "length": length}
    rows = [{"t_s": t, "frame_index": int(t * 30), "stage": STAGES[c], "decoded": STAGES[c], "note": notes.get(i, "")}
            for i, (t, c) in enumerate(zip(times, cls))]
    return segments_from_times(tm, length, NAMES), tm, rows


def _cls(n_final=5, n_done=4, skip=()):
    """not started 3, stages 1..4 three frames each (minus `skip`), final fold n_final, done n_done."""
    out = [0] * 3
    for k in range(1, 5):
        out += [] if k in skip else [k] * 3
    return out + [5] * n_final + [6] * n_done


def _data(eps: dict, status=None, usage=None, prompt="sha_v4", spent=None):
    """eps: {ep: (classes, notes)} -> (label-claude data, frames)."""
    data = {"_meta": {"stages": STAGES, "model": "claude-opus-5-5", "prompt_file": "p.yaml", "prompt_sha256": prompt,
                      "spent_usd": spent if spent is not None else sum((usage or {}).get(k, {}).get("cost_usd", 0)
                                                                       for k in (usage or {})),
                      "runs": [{"started": prompt, "spent_usd": 0}]},
            "_status": {}, "_times": {}, "_usage": dict(usage or {}), "_errors": {}}
    rows = []
    for ep, (classes, notes) in eps.items():
        seg, tm, r = _episode(classes, notes)
        key = str(ep)
        data[key], data["_times"][key], data["_status"][key] = seg, tm, "ok"
        rows += [{"episode_index": ep, **x} for x in r]
    data["_status"].update(status or {})
    frames = pd.DataFrame(rows, columns=["episode_index", "t_s", "frame_index", "stage", "decoded", "note"])
    return data, frames


def _done_frame(frames, ep):
    g = frames[frames["episode_index"] == ep].sort_values("t_s")
    dec = g["decoded"].tolist()
    return g["t_s"].tolist()[dec.index(DONE)] if DONE in dec else None


def _consistent(data, frames, ep):
    key = str(ep)
    d = _done_frame(frames, ep)
    assert data["_times"][key]["done_s"] == d
    assert data[key][2][-1] == int(round(d * 30))
    assert data[key][0][-1] == FINAL


# --- done-note rule --------------------------------------------------------------------------------------------
def test_moves_done_to_first_unhedged_square_and_keeps_everything_consistent():
    c = _cls()                                  # done at frame 20; final fold 15..19
    data, frames = _data({1: (c, {17: "square forming", 18: "square", 19: "square, gripper adjusting",
                                  20: "square folded shirt"})})
    new, nf, ch, warns = mcl.done_note_fix(data, frames)
    assert ch == {"1": {"done_s_old": 20.0, "done_s_new": 18.0, "note": "square"}} and not warns
    _consistent(new, nf, 1)
    assert new["1"][2][-1] == 540 and new["_times"]["1"]["done_s"] == 18.0
    assert (nf["stage"] == frames["stage"]).all()                # Claude's raw answers stay as they were
    assert data["1"][2][-1] == 600 and _done_frame(frames, 1) == 20.0   # inputs untouched
    assert new["_times"]["1"]["stage_starts_s"] == data["_times"]["1"]["stage_starts_s"]


@pytest.mark.parametrize("note", ["nearly square", "square-ish", "square forming", "Square shape forming",
                                  "near square", "rough square", "folding into square", "not square yet",
                                  "pressing square", "final square outline"])
def test_hedged_or_unanchored_notes_leave_done(note):
    data, frames = _data({1: (_cls(), {19: note})})
    assert mcl.done_note_fix(data, frames)[2] == {}


@pytest.mark.parametrize("note", ["square", "Square shape, left arm still on it", "square outline", "folded square",
                                  "Square folded outline"])
def test_strict_notes_move_done(note):
    data, frames = _data({1: (_cls(), {19: note})})
    assert mcl.done_note_fix(data, frames)[2]["1"]["done_s_new"] == 19.0


@pytest.mark.parametrize("between", ["Arms lifting part again", "Part laid over another part, refold",
                                     "left arm lays the end over", "right part folded over"])
def test_refold_after_the_square_note_keeps_final_fold(between):
    data, frames = _data({1: (_cls(), {17: "Square shape, left arm still on it", 18: between})})
    assert mcl.done_note_fix(data, frames)[2] == {}


def test_hedged_note_after_the_square_note_keeps_final_fold():
    data, frames = _data({1: (_cls(), {17: "square", 18: "outline changing"})})
    assert mcl.done_note_fix(data, frames)[2] == {}


def test_lookback_is_three_frames():
    data, frames = _data({1: (_cls(n_final=6), {16: "square"})})        # done at 21, note 5 frames before
    assert mcl.done_note_fix(data, frames)[2] == {}
    data, frames = _data({1: (_cls(n_final=6), {18: "square"})})
    assert mcl.done_note_fix(data, frames)[2]["1"]["done_s_new"] == 18.0


def test_final_fold_never_emptied():
    # final fold 2 frames (15, 16), done at 17, "square" on both: the first final frame is not a candidate
    data, frames = _data({1: (_cls(n_final=2), {15: "square", 16: "square"})})
    new, nf, ch, _ = mcl.done_note_fix(data, frames)
    assert ch["1"]["done_s_new"] == 16.0 and new["1"][1][-1] == 450 and new["1"][2][-1] == 480
    data, frames = _data({1: (_cls(n_final=1), {15: "square"})})
    assert mcl.done_note_fix(data, frames)[2] == {}


def test_no_done_skipped_stages_and_bad_status():
    eps = {1: (_cls(n_done=0), {14: "square"}),                         # never done
           2: (_cls(skip=(2,)), {16: "square"}),                         # slide skipped: still fixed
           3: ([0] * 3 + [1] * 3 + [3] * 3 + [4] * 3 + [6] * 4, {11: "square"}),   # final fold skipped
           4: (_cls(), {19: "square"})}
    data, frames = _data(eps, status={"4": "failed_invalid"})
    new, nf, ch, _ = mcl.done_note_fix(data, frames)
    assert set(ch) == {"2"}
    _consistent(new, nf, 2)
    assert new["1"] == data["1"] and new["3"] == data["3"] and new["4"] == data["4"]


def test_segments_disagreeing_with_frames_are_left_alone():
    data, frames = _data({1: (_cls(), {19: "square"})})
    data["1"][2][-1] = 606
    new, nf, ch, warns = mcl.done_note_fix(data, frames)
    assert ch == {} and len(warns) == 1 and new["1"][2][-1] == 606 and _done_frame(nf, 1) == 20.0


def test_stage_names_come_from_meta():
    data, frames = _data({1: (_cls(), {19: "square"})})
    del data["_meta"]["stages"]
    with pytest.raises(ValueError):
        mcl.done_note_fix(data, frames)


# --- merging -------------------------------------------------------------------------------------------------
def _u(cost, calls=1):
    return {"cost_usd": cost, "calls": calls, "input_tokens": 100, "answered_by_model": "claude-opus-5-5"}


def test_merge_overlap_stage_list_and_meta():
    a = _data({1: (_cls(), {})}, usage={"1": _u(0.2)})
    b = _data({2: (_cls(), {})}, usage={"2": _u(0.3)}, prompt="sha_v5")
    m, f = mcl.merge([("a", *a), ("b", *b)])
    assert sorted(k for k in m if not k.startswith("_")) == ["1", "2"]
    assert m["_meta"]["prompt_sha256"] == ["sha_v4", "sha_v5"] and m["_meta"]["model"] == "claude-opus-5-5"
    assert m["_meta"]["spent_usd"] == 0.5 and len(m["_meta"]["runs"]) == 2
    assert [s["episodes"] for s in m["_meta"]["sources"]] == [1, 1]
    assert sorted(f["episode_index"].unique()) == [1, 2]
    with pytest.raises(ValueError, match="already labeled"):
        mcl.merge([("a", *a), ("a2", *_data({1: (_cls(), {})}))])
    c = _data({3: (_cls(), {})})
    c[0]["_meta"]["stages"] = STAGES[:-1] + ["Finished"]
    with pytest.raises(ValueError, match="stage list"):
        mcl.merge([("a", *a), ("c", *c)])


@pytest.mark.parametrize("failed_first", [True, False])
def test_failed_in_one_input_usable_in_another(failed_first):
    bad = ({"_meta": {"stages": STAGES, "spent_usd": 0.1}, "_status": {"5": "failed_invalid"}, "_times": {},
            "_usage": {"5": _u(0.1)}, "_errors": {"5": "bad"}}, pd.DataFrame(
        columns=["episode_index", "t_s", "frame_index", "stage", "decoded", "note"]))
    good = _data({5: (_cls(), {})}, usage={"5": _u(0.25)})
    order = [("bad", *bad), ("good", *good)] if failed_first else [("good", *good), ("bad", *bad)]
    m, f = mcl.merge(order)
    assert m["_status"]["5"] == "ok" and "5" in m and "5" not in m["_errors"] and "5" in m["_times"]
    assert m["_usage"]["5"]["cost_usd"] == pytest.approx(0.35) and m["_usage"]["5"]["calls"] == 2
    assert f["episode_index"].unique().tolist() == [5]


def test_cli_writes_and_guards(tmp_path, capsys):
    a_data, a_frames = _data({1: (_cls(), {19: "square"}), 10: (_cls(), {})}, usage={"1": _u(0.2), "10": _u(0.1)})
    b_data, b_frames = _data({2: (_cls(), {19: "square"})}, usage={"2": _u(0.3)}, prompt="sha_v5")
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(a_data))
    pb.write_text(json.dumps(b_data))
    a_frames.to_parquet(tmp_path / "a.frames.parquet")
    b_frames.to_parquet(tmp_path / "b.frames.parquet")
    out = tmp_path / "out" / "m.json"
    mcl.main([str(pa), str(pb), "--out", str(out), "--done-note-fix", str(pa)])
    m = json.loads(out.read_text())
    f = pd.read_parquet(out.with_suffix(".frames.parquet"))
    assert set(m["_done_note_fix"]) == {"1"} and m["_times"]["2"]["done_s"] == 20.0   # b not fixed
    _consistent(m, f, 1)
    assert [s["done_note_fix"] for s in m["_meta"]["sources"]] == [True, False]
    assert "API cost in _usage $0.60" in capsys.readouterr().out
    with pytest.raises(SystemExit):                                       # exists, no --force
        mcl.main([str(pa), "--out", str(out)])
    with pytest.raises(SystemExit):                                       # writing over an input
        mcl.main([str(pa), "--out", str(pa), "--force"])
    with pytest.raises(SystemExit):                                       # fix file not an input
        mcl.main([str(pa), "--out", str(tmp_path / "x.json"), "--done-note-fix", str(pb)])
    # an input without a frames table: no merged frames, and a stale one from an earlier run is removed
    (tmp_path / "b.frames.parquet").unlink()
    mcl.main([str(pa), str(pb), "--out", str(out), "--force"])
    assert not out.with_suffix(".frames.parquet").exists()
    with pytest.raises(SystemExit):                                       # the rule needs the frames table
        mcl.main([str(pb), "--out", str(tmp_path / "y.json"), "--done-note-fix", str(pb)])


@pytest.mark.parametrize("not_started", [False, True])
def test_merged_file_feeds_claude_to_recipe(not_started):
    a = _data({1: (_cls(), {19: "square"}), 3: (_cls(), {}), 10: (_cls(), {18: "square"})})
    b = _data({2: (_cls(skip=(2,)), {}), 11: (_cls(), {})}, prompt="sha_v5")
    fixed, ff, _, _ = mcl.done_note_fix(*a)
    m, _ = mcl.merge([("a", fixed, ff), ("b", *b)])
    seed, test, done, _ = c2r.convert(json.loads(json.dumps(m)), SPLIT, NAMES, "m.json", not_started=not_started)
    assert sorted(k for k in seed if not k.startswith("_")) == ["1", "2", "3"]
    assert seed["1"][2][-1] == 570 and seed["3"][2][-1] == 600                 # 1 fixed (19 s), 3 not
    assert seed["1"][1][0] == (90 if not_started else 0)
    assert test["10"]["stages_s"][-1] == [15, 18] and test["11"]["stages_s"][-1] == [15, 20]
    assert done["done_s"] == {"1": 19, "2": 17, "3": 20, "10": 18, "11": 20}
    assert test["_exclude_episodes"] == [12, 13]
    assert done["_source"]["prompt_sha256"] == ["sha_v4", "sha_v5"]
