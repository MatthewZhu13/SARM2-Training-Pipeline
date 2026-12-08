import ast
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from sarm_pipeline import sarm2
from sarm_pipeline.config import load_config
from sarm_pipeline.dataset import Cache, WindowDataset, frame_window
from sarm_pipeline.labels import episode_labels, stage_shares

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["a", "b", "c"]


def _opensarm_get_frame_indices():
    """Pull FrameGapLeRobotDataset.get_frame_indices out of opensarm's source (avoids its heavy imports)."""
    src = (ROOT / "third_party/opensarm/lerobot/common/datasets/rm_act_pri_lerobot_dataset.py").read_text()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == "get_frame_indices":
            module = ast.Module(body=[node], type_ignores=[])
            ns = {}
            exec(compile(module, "opensarm", "exec"), ns)
            return ns["get_frame_indices"]
    raise AssertionError("get_frame_indices not found")


@pytest.mark.parametrize("stage_model", [False, True])
def test_window_matches_opensarm(stage_model):
    theirs = _opensarm_get_frame_indices()
    self = types.SimpleNamespace(stage_model=stage_model)
    for ep_start in (0, 1000):
        for idx in list(range(ep_start, ep_start + 400, 7)) + [ep_start + 2000]:
            expected = theirs(self, idx, 6, 30, ep_start, ep_start + 3000)
            assert frame_window(idx, ep_start, 6, 30, include_start=not stage_model) == expected


def test_stage_aware_progress():
    segs = (["a", "b", "c"], [10, 30, 50], [30, 50, 90])     # gap-free; frames 0-9 and 90-99 are dummy
    alpha = stage_shares([segs], NAMES)
    np.testing.assert_allclose(alpha, [0.25, 0.25, 0.5])
    stage, progress = episode_labels(100, segs, NAMES, alpha, "stage_aware")
    assert (stage[:10] == 3).all() and (stage[90:] == 3).all() and stage[10] == 0 and stage[50] == 2
    assert progress[0] == 0 and progress[9] == 0
    assert progress[30] == pytest.approx(0.25) and progress[50] == pytest.approx(0.5)
    assert progress[70] == pytest.approx(0.75) and (progress[90:] == 1).all()
    assert (np.diff(progress) >= 0).all()


def test_gap_holds_previous_stage_end():
    segs = (["a", "b"], [0, 60], [40, 100])
    _, progress = episode_labels(100, segs, ["a", "b"], np.array([0.5, 0.5]), "stage_aware")
    assert (progress[40:60] == pytest.approx(0.5)) and progress[60] == pytest.approx(0.5)


def _toy_cache(lengths=(400, 300)) -> Cache:
    n = sum(lengths)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    progress = np.concatenate([np.linspace(0, 1, n_) for n_ in lengths]).astype(np.float32)
    emb = {c: np.random.randn(n, 8).astype(np.float16) for c in ("left", "right", "top")}
    return Cache([0, 1], dict(zip([0, 1], lengths)), dict(zip([0, 1], starts.tolist())), emb,
                 np.random.randn(n, 16).astype(np.float32), np.zeros(n, dtype=np.int64), progress,
                 NAMES + ["dummy"], torch.randn(4, 8), torch.randn(8), np.zeros(16), np.ones(16), np.ones(3) / 3)


def test_reward_window_and_rewind():
    torch.manual_seed(0)
    c = _toy_cache()
    ds = WindowDataset(c, [0, 1], "reward", 6, 30, max_rewind_steps=3, rewind_prob=1.0, anchors=np.array([350]))
    item = ds[0]
    n = int(item["length"])
    assert item["img"].shape == (3, 10, 8) and 8 <= n <= 10
    assert item["progress"][0] == 0                                  # episode start
    p = item["progress"][:n].numpy()
    assert (np.diff(p[:7]) > 0).all() and (np.diff(p[6:]) < 0).all()  # forward window, then rewind goes down
    assert (item["progress"][n:] == 0).all()
    np.testing.assert_allclose(item["img"][0, 1].numpy(), c.emb["left"][200].astype(np.float32))  # 350 - 5*30


def test_no_rewind_near_episode_start_or_in_stage_mode():
    c = _toy_cache()
    ds = WindowDataset(c, [0], "reward", 6, 30, max_rewind_steps=3, rewind_prob=1.0, anchors=np.array([100]))
    assert int(ds[0]["length"]) == 7
    ds = WindowDataset(c, [0], "stage", 6, 30, max_rewind_steps=3, rewind_prob=1.0, anchors=np.array([350]))
    assert ds[0]["img"].shape[1] == 6 and int(ds[0]["length"]) == 6


def test_models_build_and_train_step():
    cfg = load_config(ROOT / "configs/smoke.yaml")
    c = _toy_cache()
    ds = WindowDataset(c, [0, 1], "reward", 6, 30, max_rewind_steps=3, rewind_prob=0.8)
    batch = {k: torch.stack([ds[i][k] for i in range(0, 600, 60)]) for k in ds[0]}
    assert sarm2.stage_groups(cfg).tolist() == [0, 2, 0, 1, 1, 3]   # the 5 folding stages + dummy
    cfg3 = cfg.__class__({**cfg, "stages": {**cfg["stages"], "names": NAMES, "groups": {"x": [0, 1], "y": [2]}}})
    stage = sarm2.build_stage_model(cfg3, 8, 16, 3)
    reward = sarm2.build_reward_model(cfg3, 8, 16, 3)
    g3 = sarm2.stage_groups(cfg3)
    out = sarm2.reward_forward(reward, stage, batch, c.stage_emb, c.task_emb, g3, 6, finetune_stage=True)
    assert out["r"].shape == (10, 10) and ((out["r"] >= 0) & (out["r"] <= 1)).all()
    loss, logs = sarm2.reward_loss(out, batch, g3, 0.2, True, 0.25)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in stage.parameters())  # joint fine-tuning


def test_config_extends_and_overrides():
    cfg = load_config(ROOT / "configs/smoke.yaml", ["train.val_every=7", "labels.progress=linear"])
    assert cfg.run_name == "smoke" and cfg.train.val_every == 7 and cfg.labels.progress == "linear"
    assert cfg.reward_model.optim.lr == 5.0e-5 and cfg.reward_model.optim.warmup_steps == 10


def test_ordered_viterbi_removes_flicker_and_stays_ordered():
    from sarm_pipeline.decode import ordered_viterbi
    rng = np.random.default_rng(0)
    truth = np.repeat([0, 1, 2, 3, 4], 40)
    probs = np.full((len(truth), 6), 0.02)
    probs[np.arange(len(truth)), truth] = 0.9
    flip = rng.choice(len(truth), 30, replace=False)                 # isolated wrong frames
    probs[flip] = 0.02
    probs[flip, (truth[flip] + 2) % 5] = 0.9
    out = ordered_viterbi(probs / probs.sum(1, keepdims=True))
    assert (np.diff(out) >= 0).all()
    assert (out == truth).mean() > 0.97


def test_separation_scores_and_auroc():
    import pandas as pd
    from sarm_pipeline.separation import auroc, episode_scores, separation_table
    assert auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert auroc(np.array([1.0]), np.array([1.0])) == 0.5
    f = np.arange(300)
    good = pd.DataFrame({"episode_index": 1, "frame_index": f, "progress": np.minimum(f / 200, 1)})
    bad = pd.DataFrame({"episode_index": 2, "frame_index": f, "progress": 0.5 * np.sin(f / 30) ** 2})
    s = episode_scores(pd.concat([good, bad]))
    assert s.loc[1, "final"] == 1.0 and s.loc[1, "backward"] == 0 and s.loc[2, "backward"] > 0
    t = separation_table(s, [1], [2])
    assert t.loc["final", "auroc"] == 1.0 and t.loc["backward", "auroc"] == 1.0 and t.loc["length_s", "auroc"] == 0.5


def test_gold_segments_end_at_episode_length():
    from sarm_pipeline.pseudo import gold_segments
    gold = {"_notes": "", "5": {"stages_s": [[0, 10], [10, 12], [12, 20], [20, 30], [30, 9999]]}, "6": {"unclear": True}}
    seg = gold_segments(gold, {5: 1000, 6: 50}, list("abcde"))
    assert list(seg) == [5] and seg[5][1] == [0, 300, 360, 600, 900] and seg[5][2][-1] == 1000


def test_v21_reader_resamples_to_pipeline_fps(tmp_path):
    import json as _json
    import pandas as pd
    from sarm_pipeline.v21 import V21Dataset
    root = tmp_path / "ds"
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    info = {"codebase_version": "v2.1", "fps": 50, "chunks_size": 1000,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": {"observation.images.top": {"dtype": "video"}, "observation.state": {"dtype": "float32"}}}
    (root / "meta" / "info.json").write_text(_json.dumps(info))
    (root / "meta" / "episodes.jsonl").write_text(_json.dumps({"episode_index": 2, "tasks": ["fold"], "length": 101}) + "\n")
    state = np.arange(101, dtype=np.float32)[:, None].repeat(3, 1)
    pd.DataFrame({"frame_index": np.arange(101)[::-1], "observation.state": list(state[::-1])}).to_parquet(
        root / "data" / "chunk-000" / "episode_000002.parquet")
    ds = V21Dataset([{"root": str(root), "offset": 100}], fps=30)
    assert list(ds.episodes.index) == [102] and ds.episodes.loc[102, "length"] == 61     # 2 s at 30 fps
    frames = ds.native_frames(102)
    assert frames[0] == 0 and frames[-1] == 100 and frames[3] == 5                    # round(3 * 50 / 30)
    s = ds.read_column([102], "observation.state")[102]
    assert s.shape == (61, 3) and (s[:, 0] == frames).all()                           # sorted by frame, then resampled
    pm = ds.pointer_map([102], {"top": "observation.images.top"})
    assert pm.loc[0, "video_frames"] == frames.tolist() and pm.loc[0, "native_fps"] == 50
    assert str(ds.video_path("observation.images.top", 0, 102)).endswith("observation.images.top/episode_000002.mp4")


def test_stall_and_splice_augmentation():
    torch.manual_seed(0)
    c = _toy_cache()
    stall = WindowDataset(c, [0, 1], "reward", 6, 30, max_rewind_steps=3, rewind_prob=1.0, stall_prob=1.0,
                          anchors=np.array([350]))
    for _ in range(5):
        item = stall[0]
        p = item["progress"][:int(item["length"])].numpy()
        assert int(item["length"]) == 7                                # no rewind on stall samples
        assert p[-1] == p[-2] and p[-1] < c.progress[350]               # frozen tail: flat, held at an earlier moment
    splice = WindowDataset(c, [0, 1], "reward", 6, 30, splice_prob=1.0, splice_s=(5.0, 10.0),
                           anchors=np.array([390]))
    item = splice[0]
    p = item["progress"][:int(item["length"])].numpy()
    assert int(item["length"]) == 7
    assert p[6] < p[5] and c.progress[390 - 300] <= p[6] <= c.progress[390 - 150]   # anchor 5-10 s back


def test_probe_edits_and_metrics():
    import pandas as pd
    from sarm_pipeline.probes import edit_rows, probe_metrics
    rng = np.random.default_rng(0)
    shown, truth, info = edit_rows(1000, "freeze", rng)
    assert len(shown) == 1600 and (truth[400:1000] == 400).all() and abs(shown[400:1000] - 400).max() <= 3
    shown, truth, info = edit_rows(1000, "reverse", rng)
    assert shown[-1] == 400 and info["peak"] == 599
    shown, _, info = edit_rows(1000, "splice", rng)
    assert shown[600] == 300 and len(shown) == 600 + 700
    # a perfect predictor (prediction = label) has zero error on every probe
    lab = np.linspace(0, 1, 1000)
    rows = []
    for pid, kind in ((11, "freeze"), (12, "reverse"), (13, "truncate"), (14, "splice")):
        shown, truth, info = edit_rows(1000, kind, rng)
        rows.append(pd.DataFrame({"episode_index": pid, "frame_index": np.arange(len(shown)),
                                  "progress_pred": lab[truth], "progress_label": lab[truth]}))
    meta = pd.DataFrame([{"probe": 11, "episode": 1, "kind": "freeze", "hold": (400, 1000)},
                         {"probe": 12, "episode": 1, "kind": "reverse", "peak": 599, "end": 799},
                         {"probe": 13, "episode": 1, "kind": "truncate"},
                         {"probe": 14, "episode": 1, "kind": "splice", "jump": 600}]).set_index("probe")
    m = probe_metrics(pd.concat(rows), meta)
    assert (m["error"] < 0.02).all(), m


def test_augment_manifest_is_reproducible():
    from sarm_pipeline.dataset import build_manifest
    c = _toy_cache()
    mk = lambda: WindowDataset(c, [0, 1], "reward", 6, 30, max_rewind_steps=3, rewind_prob=0.8,
                               stall_prob=0.2, splice_prob=0.2)
    a, b = build_manifest(mk(), seed=5, variants=2), build_manifest(mk(), seed=5, variants=2)
    assert all((a[k] == b[k]).all() for k in ("anchor", "frames", "targets", "kind"))
    assert set(np.unique(a["kind"])) == {0, 1, 2, 3}
    ds = mk()
    ds.use_manifest(a)
    assert len(ds) == 2 * 700
    i = int(np.flatnonzero(a["kind"] == 2)[0])                    # a stall sample: flat targets at its tail
    p = ds[i]["progress"][:int(ds[i]["length"])].numpy()
    assert p[-1] == p[-2]
    assert not (build_manifest(mk(), seed=6, variants=2)["frames"] == a["frames"]).all()


def test_split_exclusion_removes_from_every_part(tmp_path):
    import json as _json
    from sarm_pipeline.train import load_split
    (tmp_path / "split.json").write_text(_json.dumps({"train": [1, 2, 3], "val": [4, 5], "test": [6, 7]}))
    (tmp_path / "ex.json").write_text(_json.dumps({"episodes": [1], "incomplete": [2, 5, 7]}))
    cfg = load_config(ROOT / "configs/smoke.yaml", [f"split.file={tmp_path / 'split.json'}",
                                                     f"split.exclude_episodes_file={tmp_path / 'ex.json'}"])
    s = load_split(cfg)
    assert s["train"] == [1, 3] and s["val"] == [4] and s["test"] == [6]


def test_soft_boundary_targets_and_elapsed_time():
    c = _toy_cache()
    c.stage[:] = 0
    c.stage[200:400] = 1                                            # episode 0: stage 0 then stage 1 at frame 200
    ds = WindowDataset(c, [0], "stage", 6, 30, soft_boundary_s=1.0, elapsed_time=True, anchors=np.array([200, 185, 100, 215]))
    t200, t185, t100, t215 = (ds[i]["stage_soft"].numpy() for i in range(4))
    assert t200[1] == pytest.approx(0.5) and t200[0] == pytest.approx(0.5)       # exactly at the change
    assert t185[0] == pytest.approx(0.75) and t185[1] == pytest.approx(0.25)     # 15 frames before (0.5 s of 1 s)
    assert t100[0] == 1.0 and t215[1] == pytest.approx(0.75)
    item = ds[2]
    assert item["state"].shape[1] == 17                                         # 16 state + elapsed
    np.testing.assert_allclose(item["state"][-1, -1].item(), 100 / 30 / 60, rtol=1e-5)
    # stall augmentation: frames frozen, but the clock keeps running
    rw = WindowDataset(c, [0, 1], "reward", 6, 30, stall_prob=1.0, elapsed_time=True, anchors=np.array([350]))
    el = rw[0]["state"][:7, -1].numpy()
    assert (np.diff(el) > 0).all() and el[-1] == pytest.approx(350 / 30 / 60)


def test_class_weights_favour_rare_stages():
    from sarm_pipeline.train import class_weights
    c = _toy_cache()
    c.stage[:] = 0
    c.stage[:70] = 1                                                # stage 1 is rare (10% of frames)
    cfg = load_config(ROOT / "configs/smoke.yaml", ["stage_model.class_weight=sqrt_inv"])
    w = class_weights(cfg, c, [0, 1], "cpu").numpy()
    assert w[1] > w[0] and w[2] == 0
    freq = np.array([0.9, 0.1, 0, 0])
    assert (freq * w).sum() == pytest.approx(1.0)
