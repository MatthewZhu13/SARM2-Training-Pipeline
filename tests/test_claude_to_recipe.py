"""scripts/claude_to_recipe.py: Claude labels -> the recipe's seed / test / done files, and how the recipe reads them
(pseudo.py, gold.py, labels.py, smoothness.py, eval_task_end.py). Synthetic data only."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sarm_pipeline import pseudo, smoothness
from sarm_pipeline.config import load_config
from sarm_pipeline.gold import corrected_labels
from sarm_pipeline.labels import episode_labels
from sarm_pipeline.vlm_label import segments_from_times

ROOT = Path(__file__).resolve().parents[1]
NAMES = list(load_config(str(ROOT / "configs/hqf_pilot.yaml"), []).stages.names)
SPLIT = {"train": [1, 2], "val": [3, 4], "test": [10, 11, 12, 13]}
LENGTH = 1500                                       # 50 s at 30 fps

spec = importlib.util.spec_from_file_location("claude_to_recipe", ROOT / "scripts/claude_to_recipe.py")
c2r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c2r)


def _times(starts, done):
    return {"start_s": next(s for s in starts if s is not None), "stage_starts_s": starts, "done_s": done,
            "length": LENGTH}


def _input() -> dict:
    """label-claude output: ok, ok with a skipped slide, failed (no segments), repaired with the first fold skipped,
    no done time, an episode outside the split; test 13 is not in the file at all."""
    tm = {"1": _times([5.0, 12.0, 17.0, 31.0, 37.0], 46.0), "2": _times([4.0, None, 22.0, 38.0, 45.0], 48.0),
          "4": _times([3.0, 10.0, 15.0, 25.0, 30.0], None),
          "10": _times([5.0, 16.0, 21.0, 31.0, 36.0], 42.0), "11": _times([None, 5.0, 16.0, 32.0, 37.0], 39.0),
          "99": _times([5.0, 10.0, 15.0, 20.0, 25.0], 30.0)}
    data = {"_meta": {"model": "claude-opus-5-5", "prompt_file": "p.yaml", "prompt_sha256": "abc"},
            "_status": {"1": "ok", "2": "ok", "3": "failed_refusal", "4": "ok", "10": "ok", "11": "repaired",
                        "12": "failed_invalid", "99": "ok"},
            "_errors": {"3": "refusal (category x)", "12": "bad"}, "_times": tm, "_usage": {}}
    data.update({k: segments_from_times(t, LENGTH, NAMES) for k, t in tm.items()})
    return data


def test_convert_files():
    seed, test, done, msgs = c2r.convert(_input(), SPLIT, NAMES, "in.json")
    # seed: train/val episodes with a usable status, in label-claude's segments format; skipped stage left out
    assert sorted(k for k in seed if not k.startswith("_")) == ["1", "2", "4"]
    assert {"_protocol", "_unclear", "_notes", "_task_end"} <= set(seed)
    assert seed["_unclear"] == [3] and "failed_refusal" in seed["_notes"]["3"]
    assert seed["2"][0] == [n for n in NAMES if n != "Slide t-shirt closer"] and "skips" in seed["_notes"]["2"]
    assert seed["1"] == [NAMES, [0, 360, 510, 930, 1110], [360, 510, 930, 1110, 1380]]
    assert seed["4"][2][-1] == LENGTH                              # no done time: last stage to the end
    # test: every split test episode; stages_s in seconds, one pair per stage; failed / missing -> unclear + excluded
    assert sorted(k for k in test if not k.startswith("_")) == ["10", "11", "12", "13"]
    assert test["10"] == {"stages_s": [[0, 16], [16, 21], [21, 31], [31, 36], [36, 42]]}
    assert test["11"]["stages_s"] == [[0, 0], [0, 16], [16, 32], [32, 37], [37, 39]]
    assert test["11"]["skipped"] == [NAMES[0]] and test["11"]["unclear"] and "skips" in test["11"]["note"]
    assert test["12"]["unclear"] and test["13"]["unclear"] and test["_exclude_episodes"] == [11, 12, 13]
    assert {"_protocol", "_task_end"} <= set(test)
    # done: seconds, episodes with a done time only
    assert done["done_s"] == {"1": 46, "2": 48, "10": 42, "11": 39}
    assert any("99" in m and "not in the split" in m for m in msgs)
    assert any("3" in m and "failed_refusal" in m for m in msgs)


def test_reference_matches_claude_segments():
    """The test reference as gold.py (eval_task_end) and as pseudo.py + labels.py (SARM2 eval) read it equals the
    per-frame stages of Claude's segments, also with a skipped stage; unclear episodes are dropped."""
    data = _input()
    _, test, _, _ = c2r.convert(data, SPLIT, NAMES)
    test["11"].pop("unclear")          # excluded by default; here: the readers still handle a zero-length stage
    lengths = {ep: LENGTH for ep in SPLIT["test"]}
    segs = pseudo.gold_segments(test, lengths, NAMES)
    assert sorted(segs) == [10, 11]
    alpha = np.full(len(NAMES), 1 / len(NAMES))
    preds = pd.DataFrame([{"episode_index": ep, "frame_index": f, "stage_label": 0, "stage_decoded": 0}
                          for ep in (10, 11, 12) for f in range(LENGTH)])
    kept, dropped = corrected_labels(preds, test)
    assert dropped == [12, 13]                                        # unclear: failed, and not labeled
    for ep in (10, 11):
        want, _ = episode_labels(LENGTH, data[str(ep)], NAMES, alpha, "stage_aware")
        got, prog = episode_labels(LENGTH, segs[ep], NAMES, alpha, "stage_aware")
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(kept.loc[kept.episode_index == ep, "gold"].to_numpy(), want)
        assert prog[-1] == 1.0 and np.all(np.diff(prog) >= 0)
    assert not (kept.loc[kept.episode_index == 11, "gold"] == 0).any()      # skipped first fold: no frame of it


def _tiny_cache(tmp_path, eps):
    d = tmp_path / "cache"
    d.mkdir()
    rng = np.random.default_rng(0)
    pd.DataFrame({"episode_index": eps, "length": LENGTH, "row_start": [i * LENGTH for i in range(len(eps))]}) \
        .to_parquet(d / "index.parquet")
    np.save(d / "emb_top.npy", rng.normal(size=(LENGTH * len(eps), 8)).astype(np.float16))
    np.save(d / "state.npy", rng.normal(size=(LENGTH * len(eps), 16)).astype(np.float32))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(json.dumps({"cache_dir": str(d), "stages": {"names": NAMES}, "split": {"file": "x"},
                               "smoothness": {"gripper_dims": [7, 15]}}))
    return cfg


def _pseudo_all(tmp_path, monkeypatch, seed: dict, test: dict) -> dict:
    """Run pseudo.main with a stand-in ensemble (train/val episodes 5, 6 get 5-stage predictions)."""
    cfg = _tiny_cache(tmp_path, [1, 2, 4, 5, 6, 10, 11, 12, 13])
    f = np.arange(LENGTH)
    pred = pd.DataFrame([{"episode_index": ep, "frame_index": i, "stage_decoded": min(i // 280, 5)}
                         for ep in (5, 6) for i in f])
    monkeypatch.setattr(pseudo, "ensemble_predict", lambda cfg, runs, split: pred if split == "train" else pred[:0])
    paths = {k: tmp_path / f"{k}.json" for k in ("seed", "test", "out", "all")}
    paths["seed"].write_text(json.dumps(seed))
    paths["test"].write_text(json.dumps(test))
    monkeypatch.setattr(sys, "argv", ["pseudo", "--config", str(cfg), "--runs", "a", "--hand", str(paths["seed"]),
                                      "--gold", str(paths["test"]), "--out", str(paths["out"]),
                                      "--out-all", str(paths["all"])])
    pseudo.main()
    return json.loads(paths["all"].read_text())


def test_pseudo_and_smoothness_exclude(tmp_path, monkeypatch):
    """pseudo copies `_exclude_episodes` from the test file; smoothness lists those episodes and the seed episode
    that skips a stage as incomplete (SARM2 drops them), like the test episode that skips a stage."""
    seed, test, _, _ = c2r.convert(_input(), SPLIT, NAMES)
    lab = _pseudo_all(tmp_path, monkeypatch, seed, test)
    assert lab["_exclude_episodes"] == [11, 12, 13] and "12" not in lab and "13" not in lab
    stages = tmp_path / "all.json"
    out = tmp_path / "smooth"
    smoothness.score(str(tmp_path / "cfg.yaml"), str(stages), None, str(out), label_out=str(tmp_path / "s.json"),
                     progress_out=str(tmp_path / "p.json"))
    inc = json.loads((tmp_path / "s.json").read_text())["incomplete"]
    assert inc == [2, 11, 12, 13]
    assert json.loads((tmp_path / "p.json").read_text())["incomplete"] == inc
    assert json.loads((out / "incomplete_episodes.json").read_text()) == inc


def test_pseudo_default_unchanged(tmp_path, monkeypatch):
    """A test file without `_exclude_episodes` (labels/test_gold_v3.json) gives the same meta as before."""
    seed, test, _, _ = c2r.convert(_input(), SPLIT, NAMES)
    test.pop("_exclude_episodes")
    lab = _pseudo_all(tmp_path, monkeypatch, seed, test)
    assert [k for k in lab if k.startswith("_")] == ["_notes"]
    smoothness.score(str(tmp_path / "cfg.yaml"), str(tmp_path / "all.json"), None, str(tmp_path / "sm"),
                     label_out=str(tmp_path / "s.json"))
    assert json.loads((tmp_path / "s.json").read_text())["incomplete"] == [2]


def test_main_writes_and_refuses_overwrite(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    (tmp_path / "split.json").write_text(json.dumps(SPLIT))
    cfg.write_text(json.dumps({"stages": {"names": NAMES}, "split": {"file": str(tmp_path / "split.json")}}))
    (tmp_path / "in.json").write_text(json.dumps(_input()))
    argv = [str(tmp_path / "in.json"), "--tag", "t1", "--config", str(cfg), "--out-dir", str(tmp_path)]
    c2r.main(argv)
    assert all((tmp_path / f"claude_{k}_t1.json").exists() for k in ("seed", "test", "done"))
    with pytest.raises(SystemExit):
        c2r.main(argv)
    c2r.main(argv + ["--force"])
    for bad in ("end", "a/b"):
        with pytest.raises(SystemExit, match="tag"):
            c2r.main(argv[:2] + [bad] + argv[3:] + ["--force"])
    (tmp_path / "split.json").write_text(json.dumps({**SPLIT, "val": [3]}))     # no usable seed episode in val
    with pytest.raises(SystemExit, match="val"):
        c2r.main(argv + ["--force"])


def test_eval_scripts_take_label_files(tmp_path):
    """eval_task_end.py --gold/--done and eval_after_done.py --done read the given files."""
    _, test, done, _ = c2r.convert(_input(), SPLIT, NAMES)
    (tmp_path / "t.json").write_text(json.dumps(test))
    (tmp_path / "d.json").write_text(json.dumps(done))
    data = _input()
    rows = []
    for ep in (10, 11):
        st, _ = episode_labels(LENGTH, data[str(ep)], NAMES, np.full(5, 0.2), "stage_aware")
        rows.append(pd.DataFrame({"episode_index": ep, "frame_index": np.arange(LENGTH), "stage_label": 0,
                                  "stage_decoded": st, "progress_pred": np.linspace(0, 1, LENGTH)}))
    pd.concat(rows, ignore_index=True).to_parquet(tmp_path / "p.parquet")
    run = lambda *a: subprocess.run([sys.executable, *a], capture_output=True, text=True, cwd=ROOT, check=True).stdout
    out = run("scripts/eval_task_end.py", str(tmp_path / "p.parquet"), "--gold", str(tmp_path / "t.json"),
              "--done", str(tmp_path / "d.json"))
    assert "stage accuracy vs" in out and "1.000  (1 episodes)" in out and "median |err| 0.0" in out
    out = run("scripts/eval_after_done.py", str(tmp_path / "p.parquet"), "--done", str(tmp_path / "d.json"))
    assert "after done (2 episodes)" in out
