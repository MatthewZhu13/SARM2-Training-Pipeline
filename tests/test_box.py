"""Box packing (configs/box_v1.yaml, README "Box packing"): several v3.0 sessions read as one dataset (global episode
ids), the public-data guard over every session, config-driven stage names (hold stages, final stage, labeler score
columns, render labels), the box prompt + camera tiling, the episode list / split and the garbled-frame check.
Synthetic data only; no network, no API."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from sarm_pipeline import data, sarm2
from sarm_pipeline import vlm_label as v
from sarm_pipeline.config import load_config
from sarm_pipeline.evaluate import final_fold_index
from sarm_pipeline.hold import fold_stage_names, hold_stage_names
from sarm_pipeline.labeler_score import STARTS, score_predictions, start_columns
from sarm_pipeline.v3 import MultiV3Dataset, V3Dataset
from sarm_pipeline.vlm_label import segments_from_times

ROOT = Path(__file__).resolve().parents[1]
BOX = load_config(str(ROOT / "configs/box_v1.yaml"), [])
BOX_NAMES = list(BOX.stages.names)
FOLD_NAMES = list(load_config(str(ROOT / "configs/hqf_pilot.yaml"), []).stages.names)
KEYS = {"top": "observation.images.topdown", "left": "observation.images.left_wrist"}


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _v3(root: Path, lengths: list[int], files_per_chunk: int = 2, state_dim: int = 3) -> Path:
    """A tiny LeRobot v3.0 dataset: episodes split over data / video files, `length` rows each."""
    feats = {"observation.state": {"dtype": "float32", "shape": [state_dim]},
             **{k: {"dtype": "video", "shape": [480, 640, 3]} for k in KEYS.values()}}
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "fps": 30, "features": feats,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}))
    rows, frames, start, t = [], {}, 0, {}
    for ep, n in enumerate(lengths):
        f = ep // files_per_chunk
        r = {"episode_index": ep, "length": n, "data/chunk_index": 0, "data/file_index": f,
             "dataset_from_index": start, "dataset_to_index": start + n}
        for k in KEYS.values():
            t0 = t.get((k, f), 0.0)
            r.update({f"videos/{k}/chunk_index": 0, f"videos/{k}/file_index": f, f"videos/{k}/from_timestamp": t0,
                      f"videos/{k}/to_timestamp": t0 + n / 30})
            t[(k, f)] = t0 + n / 30
        rows.append(r)
        frames.setdefault(f, []).append(pd.DataFrame({
            "episode_index": ep, "frame_index": np.arange(n),
            "observation.state": list(np.full((n, state_dim), ep, dtype=np.float32) + np.arange(n)[:, None])}))
        start += n
    pd.DataFrame(rows).to_parquet(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    (root / "data" / "chunk-000").mkdir(parents=True)
    for f, parts in frames.items():
        pq.write_table(pa.Table.from_pandas(pd.concat(parts, ignore_index=True)),
                       root / "data" / "chunk-000" / f"file-{f:03d}.parquet")
    return root


def _sessions(tmp_path):
    a = _v3(tmp_path / "a", [60, 45, 90])
    b = _v3(tmp_path / "b", [30, 75])
    return [{"name": "a", "repo_id": "ETHRC/a", "root": str(a), "id_offset": 0},
            {"name": "b", "repo_id": "ETHRC/b", "root": str(b), "id_offset": 1000}]


# --- multi-session dataset -----------------------------------------------------------------------
def test_multi_session_global_ids_and_files(tmp_path):
    ds = MultiV3Dataset(_sessions(tmp_path))
    assert list(ds.episodes.index) == [0, 1, 2, 1000, 1001]
    assert list(ds.episodes["session"]) == ["a", "a", "a", "b", "b"]
    assert ds.locate(1001) == (1, 1) and ds.locate(2) == (0, 2)
    with pytest.raises(KeyError):
        ds.locate(3)
    pm = ds.pointer_map([1001, 2], KEYS)
    assert list(pm["episode_index"]) == [1001, 1001, 2, 2]
    one = V3Dataset(tmp_path / "b").pointer_map([1], KEYS)
    assert pm["video_start_frame"].tolist()[:2] == one["video_start_frame"].tolist()
    r = pm.iloc[0]
    assert ds.video_path(r["video_key"], int(r["chunk_index"]), int(r["file_index"])) == \
        V3Dataset(tmp_path / "b").video_path(r["video_key"], 0, int(r["file_index"]))
    assert ds.data_files([0, 1001]) == [(0, 0), (1000, 0)]
    assert ds.data_path(1000, 0) == tmp_path / "b" / "data" / "chunk-000" / "file-000.parquet"
    assert {x[1] for x in ds.video_files([2, 1000], KEYS)} == {0, 1000}
    col = ds.read_column([1001, 0], "observation.state")
    assert set(col) == {0, 1001} and col[1001].shape == (75, 3) and col[1001][0, 0] == 1.0
    assert ds.stage_segments(1000, "dense_subtask") == ([], [], [])


def test_multi_session_overlap_and_fps_errors(tmp_path):
    s = _sessions(tmp_path)
    s[1]["id_offset"] = 2                       # session b's episode 0 would be global 2, already session a's
    with pytest.raises(ValueError, match="overlap"):
        MultiV3Dataset(s)


def test_sessions_config_open_and_select(tmp_path):
    s = _sessions(tmp_path)
    cfg = load_config(str(ROOT / "configs/box_v1.yaml"), [])
    cfg["dataset"]["sessions"] = [dict(x, root="nowhere") for x in s]
    cfg["dataset"]["session_roots"] = {"a": s[0]["root"], "b": s[1]["root"]}
    got = data.sessions(cfg)
    assert [x["root"] for x in got] == [s[0]["root"], s[1]["root"]] and got[1]["id_offset"] == 1000
    ds = data.open_dataset(cfg)
    assert isinstance(ds, MultiV3Dataset)
    cfg["dataset"]["min_length_s"] = 1.6        # 48 frames: drops 1 (45) and 1000 (30)
    assert data.select_episodes(cfg, ds) == [0, 2, 1001]
    cfg["dataset"]["min_length_s"] = None
    assert data.select_episodes(cfg, ds) == [0, 1, 2, 1000, 1001]
    cfg["dataset"]["episodes"] = "1000-1001"
    assert data.select_episodes(cfg, ds) == [1000, 1001]
    cfg["dataset"]["session_roots"] = {"zz": "x"}
    with pytest.raises(ValueError, match="names no session"):
        data.sessions(cfg)


def test_single_repo_config_unchanged():
    cfg = load_config(str(ROOT / "configs/hqf_pilot.yaml"), [])
    assert data.sessions(cfg) == []
    assert cfg.dataset.get("min_length_s") is None


def test_fetch_downloads_each_session_into_its_root(tmp_path, monkeypatch):
    s = _sessions(tmp_path)
    calls = []
    monkeypatch.setattr(data, "snapshot_download", lambda repo, **kw: calls.append((repo, kw)))
    cfg = load_config(str(ROOT / "configs/box_v1.yaml"), [])
    cfg["dataset"]["sessions"] = s
    cfg["dataset"]["cameras"] = {"top": KEYS["top"]}
    cfg["dataset"]["min_length_s"] = None
    cfg["dataset"]["episodes"] = [2, 1001]
    ds, eps = data.fetch(cfg)
    assert eps == [2, 1001] and isinstance(ds, MultiV3Dataset)
    meta = [c for c in calls if c[1]["allow_patterns"] == ["meta/*"]]
    files = {c[0]: c[1] for c in calls if c[1]["allow_patterns"] != ["meta/*"]}
    assert [c[0] for c in meta] == ["ETHRC/a", "ETHRC/b"]
    assert files["ETHRC/a"]["local_dir"] == s[0]["root"]
    assert files["ETHRC/a"]["allow_patterns"] == ["data/chunk-000/file-001.parquet",
                                                  "videos/observation.images.topdown/chunk-000/file-001.mp4"]
    assert files["ETHRC/b"]["allow_patterns"] == ["data/chunk-000/file-000.parquet",
                                                  "videos/observation.images.topdown/chunk-000/file-000.mp4"]


# --- public-data guard ---------------------------------------------------------------------------
def test_public_guard_checks_every_session():
    v.check_public(BOX)                                                  # five ETHRC sessions
    v.check_public(load_config(str(ROOT / "configs/box_bad_noe.yaml"), []))
    v.check_public(load_config(str(ROOT / "configs/hqf_pilot.yaml"), []))
    v.check_public(load_config(str(ROOT / "configs/hqf_pilot.yaml"), ["dataset.repo_id=ETHRC/whatever"]))
    cfg = load_config(str(ROOT / "configs/box_v1.yaml"), [])
    cfg["dataset"]["sessions"] = list(cfg["dataset"]["sessions"]) + [{"name": "c", "repo_id": "acme/client_box",
                                                                      "root": "x", "id_offset": 9000}]
    with pytest.raises(ValueError, match="acme/client_box"):
        v.check_public(cfg)
    cfg["dataset"]["sessions"] = [{"name": "c", "root": "x", "id_offset": 0}]          # no repo_id: local data
    with pytest.raises(ValueError, match="public"):
        v.check_public(cfg)
    for override in (["dataset.format=v2.1"], ["dataset.sessions=null", "dataset.repo_id=null"]):
        with pytest.raises(ValueError, match="public"):
            v.check_public(load_config(str(ROOT / "configs/box_v1.yaml"), override))


# --- config-driven stage names -------------------------------------------------------------------
def test_box_config_and_groups():
    assert BOX_NAMES == ["Put the fan in the box", "Fold in the side flaps", "Close the lid"]
    assert sarm2.stage_groups(BOX).tolist() == [0, 1, 1, 2]
    assert dict(BOX.dataset.cameras) == {"top": "observation.images.topdown", "left": "observation.images.left_wrist",
                                         "right": "observation.images.right_wrist"}
    noe = load_config(str(ROOT / "configs/box_bad_noe.yaml"), [])
    assert {s["name"] for s in noe.dataset.sessions} == {s["name"] for s in BOX.dataset.sessions} | {"noe-exploring"}
    assert "mon-tom-mat" not in json.dumps(BOX.dataset.sessions) + json.dumps(noe.dataset.sessions)
    assert BOX.reward_model.steps == 20000 and BOX.eval.decode_back_penalty == 320
    assert BOX.episode_stage.hold_pos_weight == 4.0 and BOX.episode_stage.hold_share == "auto"


def test_hold_stages_and_final_stage():
    assert hold_stage_names(FOLD_NAMES) == fold_stage_names(FOLD_NAMES)                   # folding: unchanged
    assert final_fold_index(FOLD_NAMES + ["dummy"]) == 4
    assert fold_stage_names(BOX_NAMES) == ["Fold in the side flaps"]                    # why box needs the config
    assert hold_stage_names(BOX_NAMES, BOX.stages.hold_stages) == BOX_NAMES
    assert final_fold_index(BOX_NAMES + ["dummy"], BOX.stages.hold_stages) == 2
    assert hold_stage_names(BOX_NAMES, ["Close the lid", "Put the fan in the box"]) == ["Put the fan in the box",
                                                                                       "Close the lid"]
    with pytest.raises(ValueError, match="not stage names"):
        hold_stage_names(BOX_NAMES, ["Slide t-shirt closer"])


def _box_input():
    tm = {"1": {"start_s": 3.0, "stage_starts_s": [3.0, 10.0, 18.0], "done_s": 26.0, "length": 900},
          "2": {"start_s": 2.0, "stage_starts_s": [2.0, 9.0, 17.0], "done_s": 25.0, "length": 900},
          "3": {"start_s": 4.0, "stage_starts_s": [4.0, 12.0, 20.0], "done_s": 27.0, "length": 900}}
    out = {"_meta": {"model": "m"}, "_status": {k: "ok" for k in tm}, "_times": tm}
    out.update({k: segments_from_times(t, 900, BOX_NAMES) for k, t in tm.items()})
    frames = list(range(0, 900, 30))
    notes = {}
    for k, t in tm.items():
        n = ["right arm carrying fan"] * 30
        for s0 in (int(t["stage_starts_s"][0]) + 2, int(t["stage_starts_s"][1]) + 2, int(t["stage_starts_s"][2]) + 2):
            n[s0] = n[s0 + 1] = "both arms waiting"
        notes[k] = (frames, n)
    return out, notes


def test_claude_to_recipe_box_holds_in_every_work_stage():
    c2r = _script("claude_to_recipe")
    inp, notes = _box_input()
    split = {"train": [1], "val": [2], "test": [3]}
    seed, test, done, _ = c2r.convert(inp, split, BOX_NAMES, not_started=True, frame_notes=notes,
                                      hold_stages=list(BOX.stages.hold_stages), subject="fan, a side flap or the lid")
    assert seed["_hold"]["1"] == [[150, 210], [360, 420], [600, 660]]                 # one 2-s wait per stage
    assert test["_hold"]["3"] == [[180, 240], [420, 480], [660, 720]]
    assert seed["1"] == [BOX_NAMES, [90, 300, 540], [300, 540, 780]] and done["done_s"] == {"1": 26, "2": 25, "3": 27}
    assert "fan, a side flap or the lid" in seed["_protocol"] and "hold stage" in seed["_hold_rule"]
    seed_f, *_ = c2r.convert(inp, split, BOX_NAMES, not_started=True, frame_notes=notes)    # fold rule: flaps only
    assert seed_f["_hold"]["1"] == [[360, 420]]
    assert "inside a fold stage" in seed_f["_hold_rule"] and "touches the shirt" in seed_f["_protocol"]


def test_labeler_score_columns():
    assert start_columns(5) == STARTS
    cols = start_columns(3, list(BOX.stages.short_names))
    assert cols == {0: "fan_into_the_box", 1: "fold_in_side_flaps", 2: "close_the_lid"}
    assert start_columns(3) == {0: "s1", 1: "s2", 2: "s3"}
    f = np.arange(0, 900)
    stage = np.where(f < 90, 3, np.where(f < 300, 0, np.where(f < 540, 1, np.where(f < 780, 2, 3))))
    preds = pd.DataFrame({"episode_index": 7, "frame_index": f, "stage_decoded": stage, "stage_label": stage})
    gold = {"7": {"stages_s": [[3, 10], [10, 18], [18, 26]]}}
    row = score_predictions(preds, gold, {7: 26.0}, n_stages=3, starts=cols)
    assert row["acc"] == 1.0 and row["done_med_abs_s"] == 0.0
    assert row["start_fan_into_the_box_med_s"] == 0 and "start_close_the_lid_within_1s" in row
    assert "start_fold_in_side_flaps_early_gt_1s" in row and "start_third_within_1s" not in row


def test_render_stage_labels():
    r = _script("render_episode")
    short, colors = r.stage_labels(FOLD_NAMES)
    assert short == r.SHORT and colors == r.COLORS                                      # folding: unchanged
    short, colors = r.stage_labels(BOX_NAMES, list(BOX.stages.short_names))
    assert short == list(BOX.stages.short_names) + ["done / outside the task"] and len(colors) == 4
    with pytest.raises(ValueError):
        r.stage_labels(BOX_NAMES, ["a"])


# --- prompt and camera tiling --------------------------------------------------------------------
def test_box_prompt_matches_config():
    p = v.load_claude_prompt(str(ROOT / "prompts/box_claude.yaml"), BOX_NAMES)
    assert p["stages"] == ["Not started", *BOX_NAMES, "Done"] and p["cameras"] == ["top", "left", "right"]
    assert all(c in BOX.dataset.cameras for c in p["cameras"])
    assert "box closed" in p["system"] and "{n}" in p["intro"]
    for word in ("waiting", "adjusting", "retracting", "reaching toward"):     # hold.is_hold vocabulary
        assert word in p["system"]
    from sarm_pipeline.hold import is_hold
    assert is_hold("both arms waiting") and is_hold("right arm retracting after releasing the fan")
    assert not is_hold("left arm folding the side flap in") and not is_hold("right arm lowering the fan into the box")


def test_tile_frames():
    main = [(0.0, Image.new("RGB", (640, 480), "red")), (1.0, Image.new("RGB", (640, 480), "red"))]
    left = [(0.0, Image.new("RGB", (640, 480), (0, 255, 0))), (1.0, Image.new("RGB", (640, 480), (0, 255, 0)))]
    right = [(0.0, Image.new("RGB", (640, 480), "blue"))]                      # t=1 missing: frame left out
    out = v.tile_frames(main, [left, right])
    assert [t for t, _ in out] == [0.0] and out[0][1].size == (640, 720)
    im = out[0][1]
    assert im.getpixel((10, 10)) == (255, 0, 0) and im.getpixel((10, 600))[1] > 200 and im.getpixel((630, 600))[2] > 200


# --- episode list / split ------------------------------------------------------------------------
def test_box_episode_list():
    bel = _script("box_episode_list")
    sess = [{"name": n, "repo_id": f"ETHRC/{n}", "id_offset": o} for n, o in
            (("s19", 0), ("fri", 1000), ("sat", 4000), ("tue", 5000), ("wed", 6000))]
    lens = {"s19": [900] * 14, "fri": [900] * 8, "sat": [900] * 133, "tue": [900] * 20, "wed": [900] * 50}
    lens["sat"][12] = lens["tue"][19] = 90                                     # 3-s aborted recordings
    lengths = {k: pd.Series(v) for k, v in lens.items()}
    out, split = bel.build(sess, lengths, 10, 40, 50, 2, 42)
    assert out["excluded_short"] == [4012, 5019]
    assert len(out["test"]) == 40 and len(out["seed"]) == 50 and len(out["pilot"]) == 10
    assert not set(out["test"]) & set(out["seed"]) and set(out["pilot"]) <= set(out["seed"]) | set(out["test"])
    for s in sess:
        lo, hi = s["id_offset"], s["id_offset"] + 1000
        for role in ("test", "seed"):
            assert sum(lo <= e < hi for e in out[role]) >= 2
        assert sum(lo <= e < hi for e in out["pilot"]) == 2
    assert split["test"] == out["test"]
    assert sorted(split["train"] + split["val"] + split["test"]) == split["episodes"]
    assert 4012 not in split["episodes"] and len(split["episodes"]) == 223
    assert set(out["seed"]) & set(split["val"]) and set(out["seed"]) & set(split["train"])
    again, _ = bel.build(sess, lengths, 10, 40, 50, 2, 42)
    assert again == out                                                           # fixed seed


def test_box_episode_list_file_matches_split():
    lst = json.loads((ROOT / "labels/box_claude_episodes.json").read_text())
    split = json.loads((ROOT / "splits/box_v1.json").read_text())
    assert split["test"] == lst["test"] and set(lst["seed"]) <= set(split["train"]) | set(split["val"])
    assert set(lst["seed"]) & set(split["val"])                                  # claude_to_recipe needs a seed in val
    assert not {e for e in split["episodes"] if 2000 <= e < 4000}                # no mon-tom-mat / noe episodes


# --- garbled frames ------------------------------------------------------------------------------
def test_frame_scores_and_marking():
    cf = _script("check_frames")
    rng = np.random.default_rng(0)
    clean = np.clip(rng.normal(100, 20, (480, 640, 3)), 0, 255).astype(np.uint8)
    sat, gray, aniso = cf.frame_scores(clean)
    assert sat < 0.01 and gray < 0.01 and aniso < 1.3
    bad = clean.copy()
    bad[240:] = 128                                                           # missing slice painted mid grey
    bad[100:140] = (0, 0, 120)                                                # flat navy band
    sat, gray, aniso = cf.frame_scores(bad)
    assert sat > 0.03 and gray > 0.25
    df = pd.DataFrame({"session": "s", "camera": "right", "episode": 1, "frame": np.arange(0, 60, 3),
                       "t_s": np.arange(0, 60, 3) / 30, "sat": 0.0, "gray": 0.0, "aniso": 1.0, "frozen": False})
    df.loc[2, "sat"] = 0.5
    df.loc[3, "frozen"] = True                                                # repeats the broken picture
    df.loc[8, "gray"] = 0.5                                                   # 0.6 s later: the gap is filled
    m = cf.mark(df, 0.03, 0.25, 1.8)
    assert m["garbled"].tolist() == [False, False] + [True] * 7 + [False] * 11
    st = cf.stretches(m)
    assert st.to_dict("records") == [{"session": "s", "camera": "right", "episode": 1, "start_s": 0.2, "end_s": 0.8}]


# --- unlabeled episodes in the cache (box episodes before the stage labeler) ---------------------
def test_cache_with_unlabeled_episodes(tmp_path):
    import torch
    from sarm_pipeline.dataset import load_cache, require_labels
    names = BOX_NAMES
    lengths = {1: 90, 2: 60, 3: 30}
    pd.DataFrame({"episode_index": list(lengths), "length": list(lengths.values()),
                  "row_start": [0, 90, 150]}).to_parquet(tmp_path / "index.parquet")
    (tmp_path / "segments.json").write_text(json.dumps({str(e): [[], [], []] for e in lengths}))
    np.save(tmp_path / "state.npy", np.random.default_rng(0).normal(size=(180, 4)).astype(np.float32))
    np.save(tmp_path / "emb_top.npy", np.zeros((180, 8), np.float16))
    torch.save({"stage_names": names + ["dummy"], "stage_emb": torch.zeros(4, 8), "task": "t",
                "task_emb": torch.zeros(8)}, tmp_path / "text.pt")
    over = tmp_path / "seed.json"
    over.write_text(json.dumps({"1": [names, [0, 30, 60], [30, 60, 90]]}))
    c = load_cache(tmp_path, ["top"], names, "stage_aware", [1, 2], segments_override=str(over))
    assert c.unlabeled == [2, 3] and (c.stage[90:] == 3).all() and (c.progress[90:] == 0).all()
    assert c.progress[89] > 0.9
    require_labels(c, [1], "x")
    with pytest.raises(ValueError, match="no stage labels"):
        require_labels(c, [1, 3], "train-stage")
    c = load_cache(tmp_path, ["top"], names, "stage_aware", [2, 3])      # nothing labeled: labeler use only
    assert c.unlabeled == [1, 2, 3] and np.allclose(c.alpha, 1 / 3)


def test_box_hold_words():
    """Box notes name both arms; one arm working while the other waits is active, not a hold (verifier 2026-12-24)."""
    from sarm_pipeline.hold import is_hold
    for note in ["Left gripper closing the lid; right arm waiting.",
                 "Right arm lowering fan into position inside the box; left arm idle.",
                 "Lid swinging over the opening, left arm idle",
                 "Right arm places the fan in the box; left arm waiting",
                 "Left gripper pushes the left side flap in; right arm retracting"]:
        assert not is_hold(note), note
    for note in ["Both arms retracting; box closed", "Arms idle, waiting", "Left gripper adjusting the lid tab",
                 "Right arm moving to the lower right", "pushing shirt into position"]:
        assert is_hold(note), note


def test_separation_sessions_skip_span_mismatch(tmp_path):
    """separation select_sessions leaves out rejected-session episodes whose video span != data length."""
    from types import SimpleNamespace
    from sarm_pipeline import separation

    class Full:
        fps = 30
        episodes = pd.DataFrame({"session": ["bad"] * 3, "length": [300, 300, 60]}, index=[3000, 3001, 3002])

        def pointer_map(self, eps, cameras):
            if eps == [3001]:
                raise ValueError("span")

    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": [1], "val": [2], "test": [5, 6]}))
    cfg = SimpleNamespace(dataset=SimpleNamespace(cameras={"top": "k"}),
                          separation={"rejected_sessions": ["bad"], "rejected_min_length_s": 5,
                                      "file": str(tmp_path / "sep.json")})
    cfg.separation = type("D", (dict,), {"__getattr__": dict.__getitem__})(cfg.separation)
    out = separation.select_sessions(cfg, SimpleNamespace(split=SimpleNamespace(file=str(split))), Full())
    assert out["accepted"] == [5, 6] and out["rejected"] == [3000]
    assert "[3001]" in out["_notes"]


def test_session_episode_subset(tmp_path):
    """A session's `episodes` reads only part of its repo (box_v2: mon-tom-mat = episodes 0-51 of the -combined repo)."""
    s = _sessions(tmp_path)
    s[1]["episodes"] = [1]
    ds = MultiV3Dataset(s)
    assert sorted(int(e) for e in ds.episodes.index) == [0, 1, 2, 1001]
    assert ds.locate(1001) == (1, 1)
    full = MultiV3Dataset([dict(x, episodes=None) for x in s])
    a = ds.pointer_map([1001], KEYS).drop(columns=["chunk_index"], errors="ignore")
    b = full.pointer_map([1001], KEYS).drop(columns=["chunk_index"], errors="ignore")
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
    s[1]["episodes"] = "0-0"
    assert sorted(int(e) for e in MultiV3Dataset(s).episodes.index) == [0, 1, 2, 1000]


def test_box_v2_config():
    cfg = load_config(str(ROOT / "configs/box_v2.yaml"), [])
    names = [s["name"] for s in cfg.dataset.sessions]
    assert "mon-tom-mat" in names and "noe-exploring" not in names
    mon = cfg.dataset.sessions[names.index("mon-tom-mat")]
    assert mon["repo_id"] == "ETHRC/yams-carton-box-closing-combined" and mon["episodes"] == "0-51"
    assert list(cfg.stages.names) == BOX_NAMES and cfg.split.file == "splits/box_v2.json"
    v1, v2 = (json.loads((ROOT / f"splits/box_v{k}.json").read_text()) for k in (1, 2))
    assert v2["test"] == v1["test"] and set(v1["train"]) <= set(v2["train"]) and set(v1["val"]) <= set(v2["val"])
    v.check_public(cfg)
