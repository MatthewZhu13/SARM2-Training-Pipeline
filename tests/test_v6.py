"""v6 labels (configs/hqf_v6.yaml): a finishing stage after the final fold with a fixed 0.03 progress share, a
hold-weighted labeler loss, the share-matched hold cutoff, and every consumer following the 6-stage list. Synthetic
data, except the byte-identity checks on the real label files."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from sarm_pipeline import embed, pseudo, smoothness
from sarm_pipeline import episode_stage as es
from sarm_pipeline.config import load_config
from sarm_pipeline.dataset import load_cache
from sarm_pipeline.decode import ordered_viterbi
from sarm_pipeline.evaluate import compute_metrics, final_fold_index
from sarm_pipeline.hold import (fold_stage_names, labeled_hold_share, note_holds, predicted_hold_share, prob_holds,
                                share_cutoff)
from sarm_pipeline.labels import episode_labels, stage_shares
from sarm_pipeline.vlm_label import segments_from_times

ROOT = Path(__file__).resolve().parents[1]
CFG5 = load_config(str(ROOT / "configs/hqf_pilot.yaml"), [])
CFG6 = load_config(str(ROOT / "configs/hqf_v6.yaml"), [])
NAMES5, NAMES = list(CFG5.stages.names), list(CFG6.stages.names)
FIN = CFG6.stages.finishing
FINAL = NAMES[4]
LENGTH = 1500
SPLIT = {"train": [1, 2], "val": [3], "test": [10, 11]}

spec = importlib.util.spec_from_file_location("claude_to_recipe", ROOT / "scripts/claude_to_recipe.py")
c2r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c2r)


def test_v6_config():
    assert NAMES[:5] == NAMES5 and NAMES[5] == FIN and len(NAMES) == 6
    assert dict(CFG6.labels.fixed_shares) == {FIN: 0.03}
    assert CFG6.reward_model.steps == 20000 and CFG5.reward_model.steps == 30000
    assert CFG6.episode_stage.hold_pos_weight == 4.0 and CFG6.episode_stage.hold_share == "auto"
    assert dict(CFG6.stages.groups)["finishing"] == [5] and "two_arm_fold" in CFG6.stages.groups
    assert fold_stage_names(NAMES) == fold_stage_names(NAMES5)      # finishing is no fold stage: never holds
    assert final_fold_index(NAMES + ["dummy"]) == 4 == final_fold_index(NAMES5 + ["dummy"])


# ---------------------------------------------------------------- fixed shares
SEGS = [[NAMES5 + [FIN], [0, 300, 400, 800, 1000, 1300], [300, 400, 800, 1000, 1300, 1360]],
        [NAMES5, [0, 200, 300, 700, 900], [200, 300, 700, 900, 1200]]]


def test_fixed_shares():
    a0 = stage_shares(SEGS, NAMES)
    np.testing.assert_array_equal(stage_shares(SEGS, NAMES, None), a0)        # default = the original
    np.testing.assert_array_equal(stage_shares(SEGS, NAMES, {}), a0)
    a = stage_shares(SEGS, NAMES, {FIN: 0.03})
    assert a[5] == 0.03 and a.sum() == pytest.approx(1.0) and a[:5].sum() == pytest.approx(0.97)
    free = np.mean([np.array([300, 100, 400, 200, 300]) / 1300, np.array([200, 100, 400, 200, 300]) / 1200], 0)
    np.testing.assert_allclose(a[:5], free / free.sum() * 0.97)              # time shares of the other stages
    with pytest.raises(ValueError, match="not config stages"):
        stage_shares(SEGS, NAMES, {"nope": 0.1})
    with pytest.raises(ValueError, match="sum below 1"):
        stage_shares(SEGS, NAMES, {FIN: 1.0})


def test_progress_with_finishing():
    a = stage_shares(SEGS, NAMES, {FIN: 0.03})
    st, pr = episode_labels(1500, SEGS[0], NAMES, a, "stage_aware")
    assert pr[1299] == pytest.approx(0.97, abs=1e-3)                          # last lay-over: ~0.97
    assert pr[1300] == pytest.approx(0.97) and pr[1359] == pytest.approx(0.97 + 0.03 * 59 / 60, abs=1e-6)
    assert (pr[1360:] == 1).all() and (np.diff(pr) >= 0).all() and (st[1300:1360] == 5).all() and st[1360] == 6
    st, pr = episode_labels(1500, SEGS[1], NAMES, a, "stage_aware")           # no finishing: 0.97 -> 1.0 at done
    assert pr[1199] == pytest.approx(0.97, abs=1e-3) and pr[1200] == 1.0 and not (st == 5).any()


def _cache_dir(tmp_path, names, text_file="text.pt"):
    d = tmp_path / "cache"
    d.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    pd.DataFrame({"episode_index": [1, 2], "length": LENGTH, "row_start": [0, LENGTH]}).to_parquet(d / "index.parquet")
    (d / "segments.json").write_text(json.dumps({"1": SEGS[1], "2": SEGS[1]}))
    torch.save({"stage_names": names + ["dummy"], "stage_emb": torch.randn(len(names) + 1, 8), "task": "Fold the "
                "T-shirt properly", "task_emb": torch.randn(8)}, d / text_file)
    np.save(d / "state.npy", rng.normal(size=(2 * LENGTH, 4)).astype(np.float32))
    np.save(d / "emb_top.npy", rng.normal(size=(2 * LENGTH, 8)).astype(np.float16))
    return d


def test_load_cache_fixed_shares_and_text_file(tmp_path):
    d = _cache_dir(tmp_path, NAMES5)
    over = tmp_path / "over.json"
    over.write_text(json.dumps({"1": SEGS[0], "2": SEGS[1]}))
    with pytest.raises(ValueError, match="different stage names"):
        load_cache(d, ["top"], NAMES, "stage_aware", [1, 2], segments_override=str(over))
    with pytest.raises(FileNotFoundError, match="sarm_pipeline text"):
        load_cache(d, ["top"], NAMES, "stage_aware", [1, 2], segments_override=str(over), text_file="text_v6.pt")
    _cache_dir(tmp_path, NAMES, "text_v6.pt")
    c = load_cache(d, ["top"], NAMES, "stage_aware", [1, 2], segments_override=str(over),
                   fixed_shares={FIN: 0.03}, text_file="text_v6.pt")
    assert c.alpha[5] == 0.03 and c.stage_names[-1] == "dummy" and len(c.stage_names) == 7
    assert c.progress[1299] == pytest.approx(0.97, abs=1e-3) and (c.stage[1300:1360] == 5).all()


def test_text_step_reuses_old_embeddings(tmp_path, monkeypatch):
    d = _cache_dir(tmp_path, NAMES5)
    calls = []

    class Enc:
        def __init__(self, *a):
            pass

        def texts(self, t):
            calls.append(list(t))
            return torch.ones(len(t), 8)

    monkeypatch.setattr(embed, "SiglipEncoder", Enc)
    cfg = load_config(str(ROOT / "configs/hqf_v6.yaml"), [f"cache_dir={d}", "train.device=cpu"])
    embed.write_stage_text(cfg)
    base, new = torch.load(d / "text.pt"), torch.load(d / "text_v6.pt")
    assert calls == [[FIN]] and new["stage_names"] == NAMES + ["dummy"]
    assert torch.equal(new["stage_emb"][:5], base["stage_emb"][:5]) and torch.equal(new["stage_emb"][6], base["stage_emb"][5])
    assert torch.equal(new["stage_emb"][5], torch.ones(8)) and torch.equal(new["task_emb"], base["task_emb"])
    embed.write_stage_text(cfg)                                                 # up to date: nothing encoded
    assert calls == [[FIN]]


# ---------------------------------------------------------------- finishing from Claude's notes
def _notes(final_notes: dict[int, str]):
    f = list(range(0, LENGTH, 30))
    notes = ["folding"] * len(f)
    for s, n in final_notes.items():
        notes[s] = n
    return f, notes


SEG5 = [NAMES5, [150, 360, 510, 930, 1110], [360, 510, 930, 1110, 1380]]       # final fold 37-46 s, done 46 s


def test_last_layover_and_finishing():
    # active up to 40 s, then holds: last lay-over = 41 s (end of the 40 s note), finishing 41-46 s
    seg, lay = c2r.add_finishing(SEG5, _notes({41: "Adjusting.", 42: "Manipulating.", 43: "Pressing", 44: "Same.",
                                               45: "Released"}), FINAL, FIN)
    assert lay == 1230 and seg == [NAMES5 + [FIN], SEG5[1] + [1230], [360, 510, 930, 1110, 1230, 1380]]
    # a refold later counts as active: the later lay-over wins
    seg, lay = c2r.add_finishing(SEG5, _notes({41: "Adjusting.", 42: "Adjusting.", 43: "Right arm lifts part, "
                                               "refolding.", 44: "Pressing", 45: "Adjusting."}), FINAL, FIN)
    assert lay == 1320 and seg[0][-1] == FIN and seg[1][-1] == 1320
    # gap < 1 s: the last note before done is active -> no finishing, final fold runs to done
    seg, lay = c2r.add_finishing(SEG5, _notes({41: "Adjusting.", 45: "Laying folded part"}), FINAL, FIN)
    assert lay == 1380 and seg == SEG5
    # no active note in the final fold -> no finishing
    seg, lay = c2r.add_finishing(SEG5, _notes({s: "Adjusting." for s in range(37, 50)}), FINAL, FIN)
    assert lay == 1380 and seg == SEG5
    assert c2r.last_layover(*_notes({}), [NAMES5[:4], SEG5[1][:4], SEG5[2][:4]], FINAL) is None
    # state-only notes after the last fold are not a lay-over even though hold.is_hold calls them active
    seg, lay = c2r.add_finishing(SEG5, _notes({41: "square forming", 42: "nearly square", 43: "Arm on shirt",
                                               44: "folded, printed side up", 45: "Shirt moved"}), FINAL, FIN)
    assert lay == 1230 and seg[0][-1] == FIN


def test_is_layover():
    layover = ["folding", "Folding over", "Finishing fold", "laying down", "Part laid over another part, refold",
               "Right arm lifts part, refolding.", "Shirt being folded and turned, both arms on it.", "tucking",
               "Turning/laying part over", "Folding/pressing", "corner lifted and laid", "Rearranging, flipping part"]
    state = ["square forming", "nearly square", "arm on shirt", "folded, printed side up", "Shirt moved",
             "Both arms pulling edges", "Arms placing shirt", "Continuing", "Left gripper finishing.", "adjusting fold",
             "Adjusting.", "Pressing", "", None, "folded over, design visible"]
    assert all(c2r.is_layover(n) for n in layover)
    assert not any(c2r.is_layover(n) for n in state)


def _input():
    tm = {"1": [5.0, 12.0, 17.0, 31.0, 37.0, 46.0], "2": [0.0, None, 15.0, 30.0, 36.0, 44.0],
          "3": [4.0, 11.0, 16.0, 28.0, 33.0, 40.0], "10": [6.0, 16.0, 21.0, 31.0, 37.0, 46.0],
          "11": [5.0, 10.0, 16.0, 32.0, 37.0, 39.0]}
    times = {k: {"start_s": next(s for s in v if s is not None), "stage_starts_s": v[:5], "done_s": v[5],
                 "length": LENGTH} for k, v in tm.items()}
    data = {"_meta": {"model": "m"}, "_status": {k: "ok" for k in tm}, "_errors": {}, "_times": times, "_usage": {}}
    data.update({k: segments_from_times(t, LENGTH, NAMES5) for k, t in times.items()})
    return data


def _all_notes(data):
    hold = {41: "Adjusting.", 42: "Manipulating.", 43: "Pressing", 44: "Same.", 45: "Released"}
    return {k: _notes(hold if k in ("1", "10") else {}) for k in data if not k.startswith("_")}


def test_converter_finishing():
    data, notes = _input(), _all_notes(_input())
    seed, test, done, _ = c2r.convert(data, SPLIT, NAMES, not_started=True, frame_notes=notes, finishing=FIN,
                                      finishing_notes=notes)
    assert seed["1"] == [NAMES, [150, 360, 510, 930, 1110, 1230], [360, 510, 930, 1110, 1230, 1380]]
    assert seed["2"][0] == [n for n in NAMES5 if n != NAMES5[1]]              # skipped slide, no finishing
    assert "skips" in seed["_notes"]["2"] and FIN not in seed["_notes"]["2"] and "3" not in seed["_notes"]
    assert seed["_last_fold_s"] == {"1": 41, "2": 44, "3": 40} and test["_last_fold_s"] == {"10": 41, "11": 39}
    assert test["10"]["stages_s"][-2:] == [[37, 41], [41, 46]] and "skipped" not in test["10"]
    assert test["11"]["stages_s"][-2:] == [[37, 39], [39, 39]] and not test["11"].get("unclear")   # no finishing
    assert "skipped" not in test["11"] and test["_exclude_episodes"] == []
    assert done["done_s"] == {"1": 46, "2": 44, "3": 40, "10": 46, "11": 39}
    assert done["last_fold_s"] == {"1": 41, "2": 44, "3": 40, "10": 41, "11": 39}
    assert seed["_hold"]["1"] == [] and test["_hold"]["10"] == []          # the holds are now finishing, not hold
    assert seed["_source"]["finishing"] == FIN and "_finishing_rule" in done
    # holds inside the final fold stay (before the last lay-over)
    n2 = dict(notes)
    n2["1"] = _notes({39: "Adjusting.", 40: "Adjusting.", 42: "Pressing", 43: "Adjusting.", 44: "Same.", 45: "Released"})
    seed, _, _, _ = c2r.convert(data, SPLIT, NAMES, not_started=True, frame_notes=n2, finishing=FIN, finishing_notes=n2)
    assert seed["_hold"]["1"] == [[1170, 1230]] and seed["1"][2][-2] == 1260       # lay-over 42 s (41 s note active)
    with pytest.raises(ValueError, match="done time"):
        d = _input()
        d["_times"]["3"]["done_s"] = None
        c2r.convert(d, SPLIT, NAMES, finishing=FIN, finishing_notes=notes)


@pytest.mark.skipif(not (ROOT / "labels/vlm/claude_v5.frames.parquet").exists(), reason="Claude v5 labels not here")
def test_old_outputs_byte_identical_and_v6_reproducible(tmp_path, monkeypatch):
    """Without --finishing (default config) v4 / v5ns / v5 / v5h come out byte-identical to labels/ (each from the
    input file it was made from); the v6 command reproduces labels/claude_*_v6.json."""
    monkeypatch.chdir(ROOT)
    runs = {"v4": [], "v5ns": ["--not-started"], "v5": ["--not-started"], "v5h": ["--not-started", "--hold"],
            "v6": ["--not-started", "--hold", "--finishing", "--config", "configs/hqf_v6.yaml"]}
    for tag, extra in runs.items():
        src = json.loads((ROOT / f"labels/claude_seed_{tag}.json").read_text())["_source"]["file"].split(" ")[0]
        args = [src, "--tag", tag, "--out-dir", str(tmp_path), *extra]
        c2r.main(args)
        for k in ("seed", "test", "done"):
            assert (tmp_path / f"claude_{k}_{tag}.json").read_bytes() == \
                (ROOT / f"labels/claude_{k}_{tag}.json").read_bytes(), (tag, k)


# ---------------------------------------------------------------- labeler hold loss
def test_hold_pos_weight():
    lg = torch.tensor([[0.3, -1.2, 2.0, 0.1]])
    tg = [np.array([1, 0, 1, -1], np.int8)]
    assert torch.equal(es.hold_loss(lg, tg), es.hold_loss(lg, tg, 1.0))
    assert torch.equal(es.hold_loss(lg, tg), F.binary_cross_entropy_with_logits(lg[0, :3], torch.tensor([1., 0., 1.])))
    w = es.hold_loss(lg, tg, 4.0)
    x, y = lg[0, :3], torch.tensor([1., 0., 1.])
    manual = -(4 * y * F.logsigmoid(x) + (1 - y) * F.logsigmoid(-x)).mean()
    assert w.item() == pytest.approx(manual.item()) and w > es.hold_loss(lg, tg)


# ---------------------------------------------------------------- share-matched cutoff
def _eps():
    rng = np.random.default_rng(0)
    out = []
    for _ in range(6):
        st = np.repeat([0, 1, 2, 3, 4, 6], 300)
        p = np.repeat(rng.uniform(0, 1, 180), 10)                 # steps of 10 frames, like the labeler
        out.append((p, st))
    return out


def test_share_cutoff():
    eps, folds = _eps(), [0, 2, 3, 4]
    shares = [predicted_hold_share(eps, folds, c) for c in (0.1, 0.3, 0.5, 0.7, 0.9)]
    assert all(a >= b for a, b in zip(shares, shares[1:]))         # falls as the cutoff rises
    for target in (0.1, 0.2, 0.3):
        c, s = share_cutoff(eps, folds, target)
        assert s == pytest.approx(target, abs=0.03) and s == predicted_hold_share(eps, folds, c)
    p, st = eps[0]
    held = sum(b - a for a, b in prob_holds(p, st, folds, threshold=0.4))
    assert predicted_hold_share([eps[0]], folds, 0.4) == held / 1200
    segs = {"1": [NAMES5, [0, 300, 400, 800, 1000], [300, 400, 800, 1000, 1300]]}
    assert labeled_hold_share(segs, {"1": [[100, 200], [1000, 1060]]}, fold_stage_names(NAMES)) == (160, 1200)


def _run_pseudo(tmp_path, monkeypatch, extra: list[str], cfg_extra: dict | None = None):
    d = tmp_path / "cache"
    d.mkdir(exist_ok=True)
    pd.DataFrame({"episode_index": [1, 5, 6, 10], "length": 1800}).to_parquet(d / "index.parquet")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(json.dumps({"cache_dir": str(d), "stages": {"names": NAMES}, "split": {"file": "x"},
                               **(cfg_extra or {})}))
    eps = _eps()
    pred = pd.concat([pd.DataFrame({"episode_index": ep, "frame_index": np.arange(1800), "stage_decoded": st,
                                    "p_hold": p}) for ep, (p, st) in zip([1, 5, 6], eps)], ignore_index=True)
    monkeypatch.setattr(pseudo, "ensemble_predict", lambda cfg, runs, split: pred if split == "train" else pred[:0])
    seed = {"1": [NAMES5, [0, 300, 600, 900, 1200], [300, 600, 900, 1200, 1500]], "_hold": {"1": [[0, 240]]}}
    test = {"10": {"stages_s": [[0, 10], [10, 20], [20, 30], [30, 40], [40, 50], [50, 50]]}, "_hold": {"10": []}}
    paths = {k: tmp_path / f"{k}.json" for k in ("seed", "test", "out", "all")}
    paths["seed"].write_text(json.dumps(seed))
    paths["test"].write_text(json.dumps(test))
    monkeypatch.setattr(sys, "argv", ["pseudo", "--config", str(cfg), "--runs", "a", "--hand", str(paths["seed"]),
                                      "--gold", str(paths["test"]), "--out", str(paths["out"]),
                                      "--out-all", str(paths["all"]), *extra])
    pseudo.main()
    return json.loads(paths["out"].read_text()), json.loads(paths["all"].read_text())


def test_pseudo_hold_share(tmp_path, monkeypatch):
    out0, all0 = _run_pseudo(tmp_path, monkeypatch, [])
    assert "_hold_meta" not in out0 and "_hold_meta" not in all0                # default: 0.5 cutoff, no meta
    out, lab = _run_pseudo(tmp_path, monkeypatch, ["--hold-share", "auto"])
    m = out["_hold_meta"]
    assert m["target_share"] == pytest.approx(240 / 1200, abs=1e-4) and m["episodes"] == 2   # seed 1 left out
    assert lab["_hold_meta"] == m and m["share_at_cutoff"] == pytest.approx(0.2, abs=0.03)
    eps = _eps()[1:3]
    folds = [0, 2, 3, 4]
    assert out["_hold"]["5"] == prob_holds(*eps[0], folds, threshold=m["cutoff"])
    assert out["_hold"]["1"] == [[0, 240]] and out0["_hold"]["5"] == prob_holds(*eps[0], folds)
    out2, _ = _run_pseudo(tmp_path, monkeypatch, [], {"episode_stage": {"hold_share": 0.1}})   # from the config
    assert out2["_hold_meta"]["target_share"] == 0.1 and out2["_hold_meta"]["target_from"] == "given"
    out3, _ = _run_pseudo(tmp_path, monkeypatch, ["--hold-share", "none"], {"episode_stage": {"hold_share": "auto"}})
    assert out3 == out0


# ---------------------------------------------------------------- consumers of the 6-stage list
def test_decoder_skips_finishing():
    probs = np.full((60, 7), 0.01)
    probs[:20, 3], probs[20:40, 4], probs[40:, 6] = 0.9, 0.9, 0.9           # third, final, done: no finishing
    dec = ordered_viterbi(probs / probs.sum(1, keepdims=True))
    assert set(dec[5:]) == {3, 4, 6} and (np.diff(dec) >= 0).all() and 5 not in dec   # skips finishing
    probs[35:40, 5], probs[35:40, 4] = 0.9, 0.01
    assert (ordered_viterbi(probs / probs.sum(1, keepdims=True))[35:40] == 5).all()
    segs = es.predictions_to_segments(pd.DataFrame({"episode_index": 1, "frame_index": np.arange(60),
                                                    "stage_decoded": dec}), NAMES)
    assert segs[1][0][-2:] == NAMES[3:5]


def test_smoothness_finishing_optional(tmp_path):
    d = tmp_path / "cache"
    d.mkdir()
    rng = np.random.default_rng(0)
    eps = list(range(1, 9))
    pd.DataFrame({"episode_index": eps, "length": LENGTH, "row_start": [i * LENGTH for i in range(8)]}).to_parquet(
        d / "index.parquet")
    np.save(d / "emb_top.npy", rng.normal(size=(8 * LENGTH, 8)).astype(np.float16))
    np.save(d / "state.npy", rng.normal(size=(8 * LENGTH, 16)).astype(np.float32))
    labels = {str(e): (SEGS[0] if e % 2 else SEGS[1]) for e in eps}
    labels["8"] = [NAMES5[:4], SEGS[1][1][:4], SEGS[1][2][:4]]                # no final fold: incomplete
    (tmp_path / "l.json").write_text(json.dumps(labels))
    for names, extra, want in ((NAMES, {"finishing": FIN}, [8]), (NAMES, {}, [2, 4, 6, 8])):
        cfg = tmp_path / "c.yaml"
        cfg.write_text(json.dumps({"cache_dir": str(d), "stages": {"names": names, **extra},
                                   "smoothness": {"gripper_dims": [7, 15]}}))
        smoothness.score(str(cfg), str(tmp_path / "l.json"), None, str(tmp_path / "sm"),
                         label_out=str(tmp_path / "s.json"))
        assert json.loads((tmp_path / "s.json").read_text())["incomplete"] == want


def _eval_preds():
    f = np.arange(1500)
    a = stage_shares(SEGS, NAMES, {FIN: 0.03})
    rows = []
    for ep, seg, shift in ((1, SEGS[0], 30), (2, SEGS[1], -60)):
        st, pr = episode_labels(1500, seg, NAMES, a, "stage_aware")
        dec = st.copy()
        lay = seg[2][4]
        dec[lay:lay + shift] = 4 if shift > 0 else dec[lay:lay + shift]
        if shift < 0:
            dec[lay + shift:lay] = 5                                             # finishing called 2 s early
        rows.append(pd.DataFrame({"episode_index": ep, "frame_index": f, "stage_label": st, "progress_label": pr,
                                  "progress_pred": pr, "progress_oracle": pr, "stage_pred": dec,
                                  "stage_decoded": dec}))
    return pd.concat(rows, ignore_index=True)


def test_evaluate_finishing_metrics():
    p = _eval_preds()
    m = compute_metrics(p, NAMES + ["dummy"], fps=30, stride=1, finishing=FIN)
    fm = m["finishing"]
    assert fm["episodes"] == 2 and fm["progress_at_last_layover"] == pytest.approx(0.97, abs=2e-3)
    e = fm["finishing_start_error_s"]
    assert e["episodes"] == 2 and e["mean_signed"] == pytest.approx((1 - 2) / 2) and e["median_abs"] == 1.5
    assert e["late_gt_2s"] == 0 and e["early_gt_2s"] == 0
    m0 = compute_metrics(p, NAMES + ["dummy"], fps=30, stride=1)
    assert "finishing" not in m0 and {k: v for k, v in m.items() if k != "finishing"} == m0


def test_eval_task_end_v6(tmp_path):
    data, notes = _input(), _all_notes(_input())
    _, test, done, _ = c2r.convert(data, SPLIT, NAMES, not_started=True, frame_notes=notes, finishing=FIN,
                                   finishing_notes=notes)
    (tmp_path / "t.json").write_text(json.dumps(test))
    (tmp_path / "d.json").write_text(json.dumps(done))
    rows = []
    for ep in (10, 11):
        segs = pseudo.gold_segments(test, {10: LENGTH, 11: LENGTH}, NAMES)
        st, _ = episode_labels(LENGTH, segs[ep], NAMES, np.full(6, 1 / 6), "linear")
        rng = np.random.default_rng(ep)
        rows.append(pd.DataFrame({"episode_index": ep, "frame_index": np.arange(LENGTH), "stage_label": 0,
                                  "stage_decoded": st, "progress_pred": np.linspace(0, 1, LENGTH),
                                  "p_hold": rng.uniform(0, 1, LENGTH)}))
    pd.concat(rows, ignore_index=True).to_parquet(tmp_path / "p.parquet")
    run = lambda *a: subprocess.run([sys.executable, *a], capture_output=True, text=True, cwd=ROOT, check=True).stdout
    args = ["scripts/eval_task_end.py", str(tmp_path / "p.parquet"), "--gold", str(tmp_path / "t.json"),
            "--done", str(tmp_path / "d.json"), "--config", "configs/hqf_v6.yaml"]
    out = run(*args)
    assert "1.000  (2 episodes)" in out and "median |err| 0.0" in out and "last lay-over error" in out
    out = run(*args, "--hold-cutoff", "0.8")
    assert "hold at cutoff 0.8" in out
    h = json.loads((tmp_path / "p_hold.json").read_text())
    assert h["at_cutoff"]["threshold"] == 0.8 and "threshold" not in h


def test_score_holds(tmp_path, monkeypatch):
    spec2 = importlib.util.spec_from_file_location("score_holds", ROOT / "scripts/score_holds.py")
    sh = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(sh)
    data, notes = _input(), _all_notes(_input())
    hold_notes = {k: _notes({23: "Adjusting.", 24: "Adjusting.", 25: "Adjusting."}) for k in notes}   # second fold
    seed, test, _, _ = c2r.convert(data, SPLIT, NAMES, not_started=True, frame_notes=hold_notes, finishing=FIN,
                                   finishing_notes=hold_notes)
    for k, obj in (("seed", seed), ("test", test)):
        (tmp_path / f"{k}.json").write_text(json.dumps(obj))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "hand_ens_all_w.json").write_text(json.dumps({"_hold_meta": {"cutoff": 0.3}}))
    for tag, good in (("w", True), ("u", False)):
        o = tmp_path / "runs" / f"es_{tag}_ens" / "episode_stage"
        o.mkdir(parents=True)
        for split, eps in (("val", [3]), ("test", [10, 11])):
            rows = []
            for ep in eps:
                f = np.arange(LENGTH)
                h = np.zeros(LENGTH, dtype=bool)
                for a, b in (seed if split == "val" else test)["_hold"].get(str(ep), []):
                    h[a:b] = True
                p = np.where(h, 0.4, 0.1) if good else np.full(LENGTH, 0.2)
                rows.append(pd.DataFrame({"episode_index": ep, "frame_index": f, "stage_label": 0,
                                          "stage_decoded": 4, "p_hold": p}))
            pd.concat(rows).to_parquet(o / f"predictions_{split}.parquet")
    sh.main(["weighted=w", "unweighted=u", "--config", str(ROOT / "configs/hqf_v6.yaml"), "--seed",
             str(tmp_path / "seed.json"), "--test", str(tmp_path / "test.json"), "--out", str(tmp_path / "r/sum")])
    t = pd.read_csv(tmp_path / "r/sum.csv")
    assert len(t) == 6 and set(t["split"]) == {"val", "test"}                  # u has no share cutoff: 0.5 only
    w = t[(t.run == "weighted") & (t.cutoff == "share")]
    assert (w["auroc"] == 1.0).all() and (w["frame_F1"] == 1.0).all()
    assert (t[(t.run == "weighted") & (t.cutoff == "0.5")]["frame_held"] == 0).all()
    assert (t[t.run == "unweighted"]["auroc"] == 0.5).all()
