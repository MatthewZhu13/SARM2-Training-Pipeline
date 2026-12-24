"""Stage-labeler sweep options (episode_stage.py, decode.py) and the sweep scorer (labeler_score.py). Synthetic, CPU."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from sarm_pipeline import episode_stage as es
from sarm_pipeline.config import load_config
from sarm_pipeline.dataset import Cache
from sarm_pipeline.decode import ordered_viterbi
from sarm_pipeline.labeler_score import score_predictions

ROOT = Path(__file__).resolve().parents[1]
NAMES = list(load_config(str(ROOT / "configs/hqf_pilot.yaml"), []).stages.names)


def _probs(truth, p=0.6):
    """Soft per-step probabilities: p on the true class, the rest spread evenly."""
    probs = np.full((len(truth), 6), (1 - p) / 5)
    probs[np.arange(len(truth)), truth] = p
    return probs


def test_viterbi_defaults_unchanged_and_bias_moves_boundaries():
    rng = np.random.default_rng(0)
    truth = np.repeat([0, 1, 2, 3, 4, 5], 30)
    probs = _probs(truth) + rng.uniform(0, 0.05, (len(truth), 6))
    probs /= probs.sum(1, keepdims=True)
    base = ordered_viterbi(probs)
    assert (ordered_viterbi(probs, stage_bias=None, enter_penalty=None) == base).all()
    assert (ordered_viterbi(probs, stage_bias=[0] * 6, enter_penalty=[0] * 6) == base).all()

    # an ambiguous stretch between final fold (4) and done (5): bias on done ends the final fold earlier
    amb = probs.copy()
    amb[140:150, 4], amb[140:150, 5] = 0.45, 0.40
    late = np.flatnonzero(ordered_viterbi(amb) == 5)[0]
    early = np.flatnonzero(ordered_viterbi(amb, stage_bias=[0, 0, 0, 0, 0, 0.5]) == 5)[0]
    assert late >= 150 and early <= 140

    # an ambiguous stretch between second (2) and third fold (3): bias on 2 holds it, third starts later
    amb = probs.copy()
    amb[85:90, 2], amb[85:90, 3] = 0.40, 0.45
    assert np.flatnonzero(ordered_viterbi(amb) == 3)[0] <= 85
    assert np.flatnonzero(ordered_viterbi(amb, stage_bias=[0, 0, 0.5, 0, 0, 0]) == 3)[0] >= 90

    # the done bias never applies to the dummy state before the start
    assert ordered_viterbi(probs, stage_bias=[0, 0, 0, 0, 0, 3.0])[0] == 0


def test_viterbi_enter_penalty_drops_a_short_run_and_checks_length():
    truth = np.r_[np.repeat(0, 30), np.repeat(1, 3), np.repeat(2, 30)]
    probs = _probs(truth, 0.9)
    assert 1 in ordered_viterbi(probs, switch_penalty=1, skip_penalty=0)
    out = ordered_viterbi(probs, switch_penalty=1, skip_penalty=0, enter_penalty=[0, 50, 0, 0, 0, 0])
    assert 1 not in out and (np.diff(out) >= 0).all()
    with pytest.raises(ValueError):
        ordered_viterbi(probs, stage_bias=[0, 1])


def test_stage_loss_matches_cross_entropy():
    torch.manual_seed(0)
    logits, y = torch.randn(3, 7, 6), torch.randint(0, 6, (3, 7))
    y[1, 5:] = -100                                                # padding
    ref = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100, label_smoothing=0.05)
    assert torch.equal(es.stage_loss(logits, y, 0.05), ref)       # no weights: the original call
    cw = torch.tensor([1, 1, 1.5, 1.5, 1, 2.0])
    ref_w = F.cross_entropy(logits.flatten(0, 1), y.flatten(), weight=cw, ignore_index=-100, label_smoothing=0.05)
    assert es.stage_loss(logits, y, 0.05, cw, torch.ones(3, 7)) == pytest.approx(ref_w.item(), rel=1e-5)
    # frame weights: a weighted mean of the per-step losses
    fw = torch.rand(3, 7) + 0.5
    per = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none")
    v = y.flatten() != -100
    want = (per * fw.flatten())[v].sum() / fw.flatten()[v].sum()
    assert es.stage_loss(logits, y, 0.0, None, fw).item() == pytest.approx(want.item(), rel=1e-5)


def _cache(lengths=(300, 240, 270), seed=0) -> Cache:
    rng = np.random.default_rng(seed)
    n = sum(lengths)
    starts = np.r_[0, np.cumsum(lengths)[:-1]].tolist()
    stage = np.concatenate([np.minimum(np.arange(L) * 6 // L, 5) for L in lengths]).astype(np.int64)
    emb = {c: rng.normal(size=(n, 8)).astype(np.float16) for c in ("left", "right", "top")}
    eps = list(range(len(lengths)))
    return Cache(eps, dict(zip(eps, lengths)), dict(zip(eps, starts)), emb, rng.normal(size=(n, 4)).astype(np.float32),
                 stage, np.zeros(n, np.float32), NAMES + ["dummy"], torch.randn(6, 8), torch.randn(8),
                 np.zeros(4), np.ones(4), np.ones(5) / 5)


def test_episode_inputs_options():
    c = _cache()
    frames = np.arange(0, 300, 10)
    x0, y0 = es._Episodes(c, 30).sequence(0, frames)
    assert x0.shape == (30, 3 * 8 + 4 + 2) and (y0 == c.stage[frames]).all()
    wrist = es._Episodes(c, 30, cameras=["left", "right"], time_features=False)
    assert wrist.dim == 2 * 8 + 4 and wrist.sequence(0, frames)[0].shape[1] == wrist.dim
    np.testing.assert_array_equal(wrist.sequence(0, frames)[0], np.c_[x0[:, :16], x0[:, 24:28]])   # left, right, state
    vel = es._Episodes(c, 30, velocity_s=0.5)
    xv, _ = vel.sequence(1, frames[:20])
    assert vel.dim == xv.shape[1] == 3 * 8 + 4 + 4 + 2
    r = c.row_start[1]
    np.testing.assert_allclose(xv[5, 28:32], c.state[r + 50] - c.state[r + 35], rtol=1e-6)
    np.testing.assert_allclose(xv[0, 28:32], 0)                    # clipped at the episode start
    assert es._Episodes(c, 30, use_state=False).dim == 3 * 8 + 2
    with pytest.raises(ValueError):
        es._Episodes(c, 30, cameras=["base"])


def test_boundary_weights():
    c = _cache()
    data = es._Episodes(c, 30)
    frames = np.arange(0, 300, 10)                                 # episode 0: changes every 50 frames
    w = data.boundary_weights(0, frames, 3.0, 0.5)
    near = np.abs(frames[:, None] - np.arange(50, 300, 50)[None]).min(1) <= 15
    np.testing.assert_array_equal(w, np.where(near, 4.0, 1.0))
    w5 = data.boundary_weights(0, frames, 3.0, 0.5, into=[5])      # only the change into done (frame 250)
    np.testing.assert_array_equal(w5 > 1, np.abs(frames - 250) <= 15)
    assert (data.boundary_weights(0, frames, 0.0, 1.0) == 1).all()


def _cfg(tmp_path, *overrides):
    return load_config(str(ROOT / "configs/hqf_pilot.yaml"),
                       ["episode_stage.epochs=2", "episode_stage.hidden=8", "episode_stage.batch_episodes=2",
                        f"output_dir={tmp_path}", *overrides])


@pytest.mark.parametrize("overrides", [
    [],
    ["episode_stage.class_weights=[1,1,1.5,1.5,1,2]", "episode_stage.boundary_weight=4",
     "episode_stage.boundary_into=[3,4,5]", "episode_stage.state_velocity_s=0.5", "episode_stage.time_features=false",
     "episode_stage.cameras=[left,right]", "episode_stage.subsample=5",
     "episode_stage.decode_stage_bias=[0,0,0.5,0.5,0,1]", "episode_stage.decode_enter_penalty=[0,0,0,1,1,0]"],
])
def test_fit_and_predict_with_options(tmp_path, overrides):
    cfg = _cfg(tmp_path, *overrides)
    c = _cache()
    data = es._episode_data(c, cfg)
    model = es._fit(cfg, data, 6, [0, 1], [2], tmp_path, torch.device("cpu"), ep_weight={1: 0.5})
    assert (tmp_path / "best.pt").exists()
    sub = int(cfg.episode_stage.subsample)
    preds = es.predict_episodes(model, data, [2], sub, es._decode_kw(cfg), torch.device("cpu"))
    assert len(preds) == c.length[2] and (np.diff(preds["stage_decoded"]) >= 0).all()


def test_extra_train_labels_only_touch_train_episodes(tmp_path):
    c = _cache()
    split = {"train": [0, 1], "val": [2], "test": []}
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"0": [NAMES, [0, 50, 100, 150, 200], [50, 100, 150, 200, 250]]}))
    extra = tmp_path / "extra.json"
    new = [NAMES, [0, 10, 20, 30, 40], [10, 20, 30, 40, 50]]
    extra.write_text(json.dumps({"_notes": "x", "0": new, "1": new, "2": new}))
    cfg = _cfg(tmp_path, f"labels.segments_override={seed}", f"episode_stage.extra_train_labels={extra}",
               "episode_stage.extra_train_weight=0.5")
    before = c.stage.copy()
    got = es._extra_train_labels(cfg, c, split, keep_out=set())
    assert got == {1: 0.5}                                         # 0 is a seed episode, 2 is val
    r1, r2 = c.row_start[1], c.row_start[2]
    assert (c.stage[r1:r1 + 10] == 0).all() and (c.stage[r1 + 40:r1 + 50] == 4).all() and (c.stage[r1 + 50:r2] == 5).all()
    assert (np.delete(c.stage, np.arange(r1, r2)) == np.delete(before, np.arange(r1, r2))).all()
    assert es._extra_train_labels(cfg, c, split, keep_out={1}) == {}


def test_confident_segments():
    rows = []
    for ep, conf, stages in ((1, 0.9, range(5)), (2, 0.6, range(5)), (3, 0.95, range(4)), (4, 0.99, range(5))):
        s = np.repeat(list(stages) + [5], 10)
        rows.append(pd.DataFrame({"episode_index": ep, "frame_index": np.arange(len(s)), "stage_decoded": s,
                                  "confidence": conf}))
    preds = pd.concat(rows, ignore_index=True)
    segs, conf = es.confident_segments(preds, NAMES, 0.5, exclude={4})
    assert set(conf.index) == {1, 2, 3}                            # 4 excluded (seed)
    assert set(segs) == {1}                                        # 3 misses a stage; 1 beats 2
    assert segs[1] == [NAMES, [0, 10, 20, 30, 40], [10, 20, 30, 40, 50]]


def _ep_preds(ep, stage_starts_s, done_s, length_s, fps=30):
    """Per-frame decoded stages from stage start times (seconds) and a done time."""
    f = np.arange(int(length_s * fps))
    s = np.full(len(f), 5)
    for k, st in enumerate(stage_starts_s):
        s[f >= st * fps] = k
    s[f >= done_s * fps] = 5
    return pd.DataFrame({"episode_index": ep, "frame_index": f, "stage_label": 0, "stage_pred": s, "stage_decoded": s})


def test_labeler_score():
    gold = {"_protocol": "x",
            "1": {"stages_s": [[0, 10], [10, 20], [20, 30], [30, 40], [40, 50]]},
            "2": {"stages_s": [[0, 10], [10, 10], [10, 30], [30, 40], [40, 50]], "skipped": ["Slide t-shirt closer"]},
            "3": {"stages_s": [[0, 10], [10, 20], [20, 30], [30, 40], [40, 50]], "unclear": True}}
    done = {1: 50, 2: 50, 3: 50}
    preds = pd.concat([_ep_preds(1, [0, 10, 20, 28, 40], 53, 60),       # third 2 s early, done 3 s late
                       _ep_preds(2, [0, 12, 12, 30, 39.5], 50, 60),     # slide skipped in the labels
                       _ep_preds(3, [0, 1, 2, 3, 4], 5, 60)], ignore_index=True)
    r = score_predictions(preds, gold, done)
    assert r["episodes"] == 2 and r["dropped"] == 1
    wrong = (2 + 3 + 2 + 0.5) * 30          # ep 1: third 2 s early, done 3 s late; ep 2: 10-12 s, final 0.5 s early
    assert r["acc"] == pytest.approx(1 - wrong / 3600)
    assert r["done_med_abs_s"] == pytest.approx(1.5) and r["done_mean_signed_s"] == pytest.approx(1.5)
    assert r["done_late_gt_1s"] == 1 and r["done_within_2s"] == pytest.approx(0.5)
    assert r["start_third_med_s"] == pytest.approx(-1.0)                 # -2 (ep 1) and 0 (ep 2)
    assert r["start_third_early_gt_1s"] == 1 and r["start_third_within_1s"] == pytest.approx(0.5)
    assert r["start_final_med_s"] == pytest.approx(-0.25)
    assert r["start_slide_med_s"] == pytest.approx(0.0)                  # ep 2's skipped slide is left out
    assert r["start_second_med_s"] == pytest.approx(1.0)                 # ep 2: predicted 12 s vs labeled 10 s
    assert 0 < r["acc"] < r["acc_excl_1s"] < 1


@pytest.mark.skipif(not (ROOT / "labels/claude_seed_v4.json").exists(), reason="needs the v4 label files")
def test_sweep_script_dry_run():
    import subprocess
    run = lambda *a: subprocess.run(["bash", str(ROOT / "scripts/sweep_labeler.sh"), *a], capture_output=True,  # noqa: E731
                                    text=True, env={"DRY_RUN": "1", "PATH": "/usr/bin:/bin"})
    out = run("base", "dec_done1")
    assert out.returncode == 0, out.stderr
    assert "--set run_name=es_v4x_base labels.segments_override=labels/claude_seed_v4.json" in out.stdout
    assert "es_v4x_dec_done1 es_v4x_base" in out.stdout and "sarm_pipeline.labeler_score" in out.stdout
    assert run("nope").returncode == 1
