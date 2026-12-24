"""Post-hoc fixes for late done / early third+final fold on existing SARM2 predictions (no retraining).

    .venv/bin/python scripts/posthoc_fixes.py [--preds runs/final_v4_s42/eval_test/predictions.parquet]
        [--labeler runs/es_v4_ens/episode_stage/predictions_test.parquet]
        [--gold labels/claude_test_v4.json] [--done labels/claude_done_v4.json] [--out reports/posthoc_v4]

Every fix with a free parameter is scored by 6-fold cross-validation grouped by episode: the parameter is chosen on
5 folds (by the fix's own objective, below) and the held-out fold is scored with it; held-out episodes are pooled.
The in-sample best (parameter chosen on all episodes = tuned on the test set, optimistic) is reported next to it.

Objectives (lower is better; per-episode errors clipped at 10 s, a stage never reached counts 10 s):
  done   mean |done-time error|
  folds  mean |third-fold start error| + mean |final-fold start error|
  all    done + folds
Causal = uses only frames up to now (usable online, possibly with a latency); non-causal = needs later frames.
Conventions follow scripts/eval_task_end.py / eval_after_done.py and evaluate.py (accuracy excl. frames within
1 s of a labeled stage change, done included as a change).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sarm_pipeline.gold import corrected_labels  # noqa: E402

FPS = 30
CLIP = 10.0
N_FOLDS = 6
DONE = 5                                         # dummy class (before start / after done)


# ----------------------------------------------------------------------------- data
def load_episodes(preds_path: str, gold: dict, done: dict, has_probs: bool = True) -> list[dict]:
    p = pd.read_parquet(preds_path)
    k, _ = corrected_labels(p, gold)
    eps = []
    for ep, d in k.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        starts = [s for s, _ in gold[str(ep)]["stages_s"]]
        e = {"ep": int(ep), "f": d["frame_index"].to_numpy(), "gold": d["gold"].to_numpy().astype(int),
             "label_start3": starts[3], "label_start4": starts[4], "label_done": float(done[int(ep)]),
             "dec": d["stage_decoded"].to_numpy().astype(int)}
        lab = e["gold"]
        change = e["f"][1:][lab[1:] != lab[:-1]]
        dist = np.abs(e["f"][:, None] - change[None, :]).min(1) if len(change) else np.full(len(lab), np.inf)
        e["far"] = dist > FPS
        if has_probs:
            e["prog"] = d["progress_pred"].to_numpy()
            e["prog_label"] = d["progress_label"].to_numpy()
            e["p_ft"] = d[[f"p_ft_{i}" for i in range(6)]].to_numpy()
            e["p_al"] = d[[f"p_alone_{i}" for i in range(6)]].to_numpy()
            e["argmax"] = d["stage_pred"].to_numpy().astype(int)
            e["dec_alone"] = d["stage_alone_decoded"].to_numpy().astype(int)
        else:
            e["argmax"] = d["stage_pred"].to_numpy().astype(int)
        eps.append(e)
    return eps


# ----------------------------------------------------------------------------- decoders
def viterbi(probs: np.ndarray, switch: float = 5.0, skip: float = 5.0, bias: np.ndarray | None = None
            ) -> tuple[np.ndarray, np.ndarray]:
    """sarm_pipeline.decode.ordered_viterbi plus a per-class log-probability bias. Returns
    (offline path = full Viterbi, non-causal; online path = argmax of the forward max-product score at each frame,
    made monotone with a running max over the chain; causal). Both as class indices (5 = dummy)."""
    n_st = probs.shape[1] - 1
    emit = np.array([DONE] + list(range(n_st)) + [DONE])
    logp = np.log(np.clip(probs, 1e-6, 1.0))
    if bias is not None:
        logp = logp + bias[None, :]
    logp = logp[:, emit]
    n = len(emit)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    trans = np.full((n, n), -np.inf)
    trans[i == j] = 0.0
    fwd = j > i
    trans[fwd] = -(switch + skip * (j[fwd] - i[fwd] - 1))
    T = len(logp)
    score = logp[0] + np.where(np.arange(n) <= 1, 0.0, -np.inf)
    back = np.zeros((T, n), dtype=np.int64)
    online = np.empty(T, dtype=np.int64)
    online[0] = int(score.argmax())
    for t in range(1, T):
        cand = score[:, None] + trans
        back[t] = cand.argmax(0)
        score = cand.max(0) + logp[t]
        online[t] = int(score.argmax())
    path = np.empty(T, dtype=np.int64)
    path[-1] = int(score.argmax())
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    online = np.maximum.accumulate(online)
    return emit[path], emit[online]


def chain_progress(seq: np.ndarray) -> np.ndarray:
    """Stage sequence -> monotone 'how far' index: -1 pre-start dummy, 0..4 stages, 5 post-done."""
    m = seq.astype(float).copy()
    started = np.maximum.accumulate(seq != DONE)
    m[(seq == DONE) & ~started] = -1
    return m


def seq_done_frame(seq: np.ndarray) -> int:
    """First frame of the final run of the dummy class after the last stage frame (eval_task_end.py)."""
    stage = np.flatnonzero(seq != DONE)
    return int(stage[-1] + 1) if len(stage) else 0


def first_at_least(seq: np.ndarray, k: int) -> int | None:
    hit = np.flatnonzero(chain_progress(seq) >= k)
    return int(hit[0]) if len(hit) else None


def online_argmax(e: dict) -> np.ndarray:
    """Causal per-frame argmax made monotone: stages only move forward, done only after the final fold."""
    m = chain_progress(e["argmax"])
    m[(e["argmax"] == DONE) & (np.maximum.accumulate(np.where(m == 5, 0, m)) < 4)] = -1   # done before final fold: ignore
    m = np.maximum.accumulate(m)
    out = m.astype(int)
    out[out < 0] = DONE
    return out


# ----------------------------------------------------------------------------- edits on a monotone sequence
def set_done(seq: np.ndarray, done: int) -> np.ndarray:
    s = seq.copy()
    post = (np.arange(len(s)) < done) & (chain_progress(s) == 5)
    s[post] = 4                                   # base said done earlier than the new done: still final fold
    s[done:] = DONE
    return s


def move_fold_starts(seq: np.ndarray, s3: int | None, s4: int | None) -> np.ndarray:
    """Rebuild stages 2/3/4 with new third / final fold starts (frames before the done point only)."""
    s = seq.copy()
    s2 = first_at_least(seq, 2)
    if s2 is None or s3 is None or s4 is None:
        return s
    done = seq_done_frame(seq)
    t = np.arange(len(s))
    region = (t >= s2) & (t < done)
    s[region] = np.where(t[region] < s3, 2, np.where(t[region] < s4, 3, 4))
    return s


# ----------------------------------------------------------------------------- scoring
def score_episode(e: dict, seq: np.ndarray, prog: np.ndarray | None = None, done_frame: int | None = None) -> dict:
    if done_frame is None:
        done_frame = seq_done_frame(seq)
    done_t = e["f"][min(done_frame, len(seq) - 1)] / FPS if done_frame < len(seq) else (e["f"][-1] + 1) / FPS
    s3, s4 = first_at_least(seq, 3), first_at_least(seq, 4)
    ok = seq == e["gold"]
    r = {"ep": e["ep"], "done_err": done_t - e["label_done"],
         "err3": e["f"][s3] / FPS - e["label_start3"] if s3 is not None else np.nan,
         "err4": e["f"][s4] / FPS - e["label_start4"] if s4 is not None else np.nan,
         "n": len(seq), "correct": int(ok.sum()), "n_far": int(e["far"].sum()), "correct_far": int(ok[e["far"]].sum())}
    if prog is not None:
        r["abs_prog"] = float(np.abs(prog - e["prog_label"]).sum())
        after = e["f"] / FPS >= e["label_done"]
        if after.sum() >= 15:
            ya = pd.Series(prog[after]).rolling(15, min_periods=1).median().to_numpy()
            r["after_mean"], r["after_gap"] = float(ya.mean()), float(np.abs(1 - ya).mean())
        else:
            r["after_mean"] = r["after_gap"] = np.nan
    return r


def clipped(x: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(x), CLIP, np.minimum(np.abs(x), CLIP))


def objective(recs: list[dict], kind: str) -> float:
    d = clipped(np.array([r["done_err"] for r in recs])).mean()
    f = clipped(np.array([r["err3"] for r in recs])).mean() + clipped(np.array([r["err4"] for r in recs])).mean()
    return {"done": d, "folds": f, "all": d + f}[kind]


def aggregate(recs: list[dict]) -> dict:
    de = np.array([r["done_err"] for r in recs])
    e3, e4 = np.array([r["err3"] for r in recs]), np.array([r["err4"] for r in recs])
    n = sum(r["n"] for r in recs)
    out = {"episodes": len(recs),
           "done_median_abs": float(np.median(np.abs(de))), "done_mean_signed": float(de.mean()),
           "done_within_1s": float((np.abs(de) <= 1).mean()), "done_within_2s": float((np.abs(de) <= 2).mean()),
           "done_within_4s": float((np.abs(de) <= 4).mean()),
           "third_median_signed": float(np.nanmedian(e3)), "third_median_abs": float(np.nanmedian(np.abs(e3))),
           "final_median_signed": float(np.nanmedian(e4)), "final_median_abs": float(np.nanmedian(np.abs(e4))),
           "third_early_gt2s": int((e3 < -2).sum()), "third_late_gt2s": int((e3 > 2).sum()),
           "final_early_gt2s": int((e4 < -2).sum()), "done_late_gt2s": int((de > 2).sum()),
           "J_done": objective(recs, "done"), "J_folds": objective(recs, "folds"), "J_all": objective(recs, "all"),
           "acc": sum(r["correct"] for r in recs) / n,
           "acc_excl_1s": sum(r["correct_far"] for r in recs) / sum(r["n_far"] for r in recs)}
    if "abs_prog" in recs[0]:
        out["progress_mae"] = sum(r["abs_prog"] for r in recs) / n
        out["after_done_mean"] = float(np.nanmean([r["after_mean"] for r in recs]))
        out["after_done_gap"] = float(np.nanmean([r["after_gap"] for r in recs]))
    return out


# ----------------------------------------------------------------------------- the fixes
class Ctx:
    """Caches decoder outputs per (episode, decoder settings)."""

    def __init__(self, eps):
        self.eps = eps
        self.cache = {}

    def decode(self, e, src="ft", switch=5.0, skip=5.0, b34=0.0, b5=0.0, mix=0.0, online=False):
        key = (e["ep"], src, switch, skip, b34, b5, mix)
        if key not in self.cache:
            p = e["p_ft"] if src == "ft" else e["p_al"] if src == "alone" else (1 - mix) * e["p_ft"] + mix * e["p_al"]
            bias = np.array([0, 0, 0, -b34, -b34, b5], dtype=float)
            self.cache[key] = viterbi(p, switch, skip, bias)
        return self.cache[key][1 if online else 0]


def base_seq(ctx, e, online):
    return ctx.decode(e, online=online)


def fix_identity(ctx, e, online=False, snap=False):
    seq = base_seq(ctx, e, online)
    prog = e["prog"].copy()
    if snap:
        prog[seq_done_frame(seq):] = 1.0
    return score_episode(e, seq, prog)


def run_detector(e, kind, params):
    """Causal done detectors; returns the first frame where the rule fires (None = never)."""
    prog = e["prog"]
    if kind == "progress":
        ok = prog >= params["theta"]
    elif kind == "p5":
        src = {"ft": e["p_ft"][:, 5], "alone": e["p_al"][:, 5], "mean": 0.5 * (e["p_ft"][:, 5] + e["p_al"][:, 5])}
        x = pd.Series(src[params["src"]]).rolling(params["w"], min_periods=1).mean().to_numpy()
        ok = (x >= params["tau"]) & (prog >= 0.5)
    elif kind == "plateau":
        w = int(params["W"] * FPS)
        rise = prog - np.concatenate([np.full(w, -np.inf), prog[:-w]])       # rise over the last W s
        ok = (prog >= params["low"]) & (rise <= params["eps"] * params["W"])
    else:
        raise ValueError(kind)
    k = int(params.get("k", 1))
    if k > 1:
        ok = pd.Series(ok.astype(float)).rolling(k, min_periods=k).min().fillna(0).to_numpy() > 0
    hit = np.flatnonzero(ok)
    return int(hit[0]) if len(hit) else None


def with_done(ctx, e, seq, done_frame):
    seq = set_done(seq, done_frame)
    prog = e["prog"].copy()
    prog[done_frame:] = 1.0
    return seq, prog


def fix_detector(ctx, e, online, kind, **params):
    seq = base_seq(ctx, e, online)
    fire = run_detector(e, kind, params)
    done = seq_done_frame(seq) if fire is None else min(fire, seq_done_frame(seq))
    s, p = with_done(ctx, e, seq, done)
    return score_episode(e, s, p)


def fix_detector_any(ctx, e, online, prog_params, p5_params):
    seq = base_seq(ctx, e, online)
    fires = [x for x in (run_detector(e, "progress", prog_params), run_detector(e, "p5", p5_params)) if x is not None]
    done = min(fires + [seq_done_frame(seq)])
    s, p = with_done(ctx, e, seq, done)
    return score_episode(e, s, p)


def fix_bias_plateau(ctx, e, b5, **params):
    """Online filter with a +b5 log-bias on the done class, plus the progress-plateau detector (first to fire)."""
    seq = ctx.decode(e, online=True, b5=b5)
    fire = run_detector(e, "plateau", params)
    done = seq_done_frame(seq) if fire is None else min(fire, seq_done_frame(seq))
    s, p = with_done(ctx, e, seq, done)
    return score_episode(e, s, p)


def fix_done_shift(ctx, e, online, delta):
    seq = base_seq(ctx, e, online)
    done = int(np.clip(seq_done_frame(seq) + round(delta * FPS), 1, len(seq)))
    s, p = with_done(ctx, e, seq, done)
    return score_episode(e, s, p)


def shifted_folds(seq, d3, d4, mode="shift"):
    s3, s4, s2 = first_at_least(seq, 3), first_at_least(seq, 4), first_at_least(seq, 2)
    if s3 is None or s4 is None or s2 is None:
        return seq
    done = seq_done_frame(seq)
    if mode == "shift":
        n3 = min(s3 + round(d3 * FPS), done)
        n4 = min(max(s4 + round(d4 * FPS), n3), done)
    else:                                         # minimum durations of stage 2 / stage 3
        n3 = min(max(s3, s2 + round(d3 * FPS)), done)
        n4 = min(max(s4, n3 + round(d4 * FPS)), done)
    return move_fold_starts(seq, n3, n4)


def fix_fold_shift(ctx, e, online, d3, d4, mode="shift"):
    seq = shifted_folds(base_seq(ctx, e, online), d3, d4, mode)
    return score_episode(e, seq, e["prog"])


def fix_decoder(ctx, e, online=False, **kw):
    seq = ctx.decode(e, online=online, **kw)
    return score_episode(e, seq, e["prog"])


def fix_decoder_snap(ctx, e, online=False, **kw):
    seq = ctx.decode(e, online=online, **kw)
    prog = e["prog"].copy()
    prog[seq_done_frame(seq):] = 1.0
    return score_episode(e, seq, prog)


def fix_combo(ctx, e, online, done_fix, fold_fix):
    """fold fix (shift / min duration of the stage-2/3 boundaries) on the base sequence, then the done fix."""
    seq = base_seq(ctx, e, online)
    base_done = seq_done_frame(seq)
    kind, dp = done_fix
    if kind == "shift":
        done = int(np.clip(base_done + round(dp["delta"] * FPS), 1, len(seq)))
    elif kind == "any":
        fires = [x for x in (run_detector(e, "progress", dp["prog_params"]), run_detector(e, "p5", dp["p5_params"]))
                 if x is not None]
        done = min(fires + [base_done])
    else:
        fire = run_detector(e, kind, dp)
        done = base_done if fire is None else min(fire, base_done)
    seq = set_done(seq, done)
    seq = shifted_folds(seq, fold_fix["d3"], fold_fix["d4"], fold_fix.get("mode", "shift"))
    prog = e["prog"].copy()
    prog[done:] = 1.0
    return score_episode(e, seq, prog)


def grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*axes.values())]


# ----------------------------------------------------------------------------- CV
def folds_of(eps) -> list[list[int]]:
    ids = np.array(sorted(e["ep"] for e in eps))
    perm = np.random.default_rng(0).permutation(len(ids))
    return [sorted(ids[perm[i::N_FOLDS]].tolist()) for i in range(N_FOLDS)]


def evaluate_family(ctx, fn, params_list, kind, folds):
    """Per-episode records for every parameter set, then CV selection and the in-sample best."""
    recs = []                                     # recs[i] = {ep: record}
    for prm in params_list:
        recs.append({e["ep"]: fn(ctx, e, **prm) for e in ctx.eps})
    all_eps = [e["ep"] for e in ctx.eps]
    obj_all = [objective([r[ep] for ep in all_eps], kind) for r in recs]
    best = int(np.argmin(obj_all))
    cv_recs, chosen = [], []
    for held in folds:
        train = [ep for ep in all_eps if ep not in held]
        i = int(np.argmin([objective([r[ep] for ep in train], kind) for r in recs]))
        chosen.append(params_list[i])
        cv_recs += [recs[i][ep] for ep in held]
    return {"cv": aggregate(cv_recs), "cv_obj": objective(cv_recs, kind), "chosen_per_fold": chosen,
            "insample": aggregate([recs[best][ep] for ep in all_eps]), "insample_obj": obj_all[best],
            "insample_params": params_list[best], "n_params": len(params_list), "_cv_recs": cv_recs}


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items() if not k.startswith("_")}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="runs/final_v4_s42/eval_test/predictions.parquet")
    ap.add_argument("--labeler", default="runs/es_v4_ens/episode_stage/predictions_test.parquet")
    ap.add_argument("--gold", default="labels/claude_test_v4.json")
    ap.add_argument("--done", default="labels/claude_done_v4.json")
    ap.add_argument("--out", default="reports/posthoc_v4")
    args = ap.parse_args()
    gold = json.load(open(args.gold))
    done = {int(k): v for k, v in json.load(open(args.done))["done_s"].items()}
    eps = load_episodes(args.preds, gold, done)
    ctx = Ctx(eps)
    folds = folds_of(eps)
    rows = []

    def add(name, causal, fn, params_list, kind, note=""):
        r = evaluate_family(ctx, fn, params_list, kind, folds)
        r.update(name=name, causal=causal, objective=kind, note=note)
        rows.append(r)
        c = r["cv"]
        print(f"{name:58s} cv[{kind}] {r['cv_obj']:.2f} done |e| {c['done_median_abs']:.2f} "
              f"signed {c['done_mean_signed']:+.2f} 3rd {c['third_median_signed']:+.1f} 4th {c['final_median_signed']:+.1f} "
              f"acc {c['acc']:.3f}/{c['acc_excl_1s']:.3f}", flush=True)
        return r

    # --- baselines (no parameters)
    add("baseline: offline Viterbi p_ft (current eval)", False, lambda c, e: fix_identity(c, e), [{}], "all")
    add("baseline: offline Viterbi p_alone", False,
        lambda c, e: fix_decoder(c, e, src="alone"), [{}], "all")
    add("baseline: online filter p_ft (causal Viterbi)", True, lambda c, e: fix_identity(c, e, online=True), [{}], "all")
    add("baseline: per-frame argmax, monotone (causal)", True,
        lambda c, e: score_episode(e, online_argmax(e), e["prog"]), [{}], "all")
    add("snap progress to 1 at decoded done (offline)", False, lambda c, e: fix_identity(c, e, snap=True), [{}], "all")
    add("snap progress to 1 at decoded done (online)", True,
        lambda c, e: fix_identity(c, e, online=True, snap=True), [{}], "all")

    # --- done fixes (objective: done)
    g_prog = grid(theta=[0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98], k=[1, 15, 30])
    g_p5 = grid(src=["ft", "alone", "mean"], tau=[0.05, 0.1, 0.2, 0.3, 0.5], w=[1, 15, 30], k=[1])
    g_plat = grid(W=[1.0, 2.0, 3.0], eps=[0.005, 0.01, 0.02], low=[0.75, 0.80, 0.85, 0.90])
    done_rows = {}
    for online in (False, True):
        tag = "online" if online else "offline"
        done_rows[("progress", online)] = add(
            f"done: progress >= theta for k frames ({tag} base)", online,
            lambda c, e, **p: fix_detector(c, e, online, "progress", **p), g_prog, "done")
        done_rows[("p5", online)] = add(
            f"done: mean p_done over w frames >= tau ({tag} base)", online,
            lambda c, e, **p: fix_detector(c, e, online, "p5", **p), g_p5, "done")
        done_rows[("plateau", online)] = add(
            f"done: progress plateau (rise < eps/s over W s, >= low) ({tag})", online,
            lambda c, e, **p: fix_detector(c, e, online, "plateau", **p), g_plat, "done")
    g_any = [{"prog_params": a, "p5_params": b}
             for a in grid(theta=[0.86, 0.88, 0.90, 0.92, 0.94, 0.96], k=[1, 15])
             for b in grid(src=["alone", "mean"], tau=[0.1, 0.2, 0.3, 0.5], w=[15], k=[1])]
    for online in (False, True):
        tag = "online" if online else "offline"
        done_rows[("any", online)] = add(
            f"done: progress OR p_done detector, first to fire ({tag} base)", online,
            lambda c, e, **p: fix_detector_any(c, e, online, **p), g_any, "done")
    g_shift = grid(delta=list(np.round(np.arange(-4, 2.01, 0.25), 2)))
    done_rows[("shift", False)] = add("done: constant shift of decoded done (offline)", False,
                                      lambda c, e, **p: fix_done_shift(c, e, False, **p), g_shift, "done",
                                      "earlier shift = backdating, non-causal")
    g_b5 = grid(b5=[0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
    for src in ("ft", "alone"):
        for online in (False, True):
            tag = "online" if online else "offline"
            add(f"done: Viterbi log-bias +b5 on done class, p_{src} ({tag})", online,
                lambda c, e, src=src, online=online, **p: fix_decoder_snap(c, e, online=online, src=src, **p),
                g_b5, "done", "progress snapped to 1 at decoded done")

    add("done: online filter +b5 bias AND progress plateau, first to fire", True,
        lambda c, e, **p: fix_bias_plateau(c, e, **p),
        [dict(b5=b, **q) for b in (0.0, 1.0, 2.0, 4.0) for q in g_plat], "done")

    # --- third / final fold fixes (objective: folds)
    steps = list(np.arange(0, 8.01, 1.0))
    fold_rows = {}
    for online in (False, True):
        tag = "online" if online else "offline"
        fold_rows[("shift", online)] = add(
            f"folds: delay third/final fold starts by d3/d4 s ({tag})", online,
            lambda c, e, **p: fix_fold_shift(c, e, online, mode="shift", **p), grid(d3=steps, d4=steps), "folds",
            "delaying a start is causal (latency d)")
        fold_rows[("mindur", online)] = add(
            f"folds: min duration second fold D2 / third fold D3 ({tag})", online,
            lambda c, e, **p: fix_fold_shift(c, e, online, mode="mindur", **p),
            grid(d3=[0, 4, 6, 8, 10, 12, 14, 16], d4=[0, 2, 4, 6, 8]), "folds", "d3 = D2, d4 = D3")
    g_b34 = grid(b34=[0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
    for src in ("ft", "alone"):
        for online in (False, True):
            tag = "online" if online else "offline"
            add(f"folds: Viterbi log-bias -b34 on third+final fold, p_{src} ({tag})", online,
                lambda c, e, src=src, online=online, **p: fix_decoder(c, e, online=online, src=src, **p), g_b34, "folds")

    # --- general decoder changes (objective: all)
    add("decoder: switch/skip penalty (p_ft, offline)", False, lambda c, e, **p: fix_decoder(c, e, **p),
        grid(switch=[1.0, 2.0, 5.0, 10.0, 20.0, 40.0], skip=[5.0, 20.0]), "all")
    add("decoder: switch/skip penalty (p_ft, online)", True, lambda c, e, **p: fix_decoder(c, e, online=True, **p),
        grid(switch=[1.0, 2.0, 5.0, 10.0, 20.0, 40.0], skip=[5.0, 20.0]), "all")
    add("decoder: mix (1-a) p_ft + a p_alone (offline)", False,
        lambda c, e, **p: fix_decoder(c, e, src="mix", **p), grid(mix=[0.0, 0.25, 0.5, 0.75, 1.0]), "all")
    add("decoder: mix + bias b34 + bias b5 (offline)", False,
        lambda c, e, **p: fix_decoder_snap(c, e, src="mix", **p),
        grid(mix=[0.0, 0.5, 1.0], b34=[0.0, 2.0, 4.0, 8.0], b5=[0.0, 2.0, 4.0, 8.0]), "all",
        "progress snapped to 1 at decoded done")
    add("decoder: mix + bias b34 + bias b5 (online)", True,
        lambda c, e, **p: fix_decoder_snap(c, e, src="mix", online=True, **p),
        grid(mix=[0.0, 0.5, 1.0], b34=[0.0, 2.0, 4.0, 8.0], b5=[0.0, 2.0, 4.0, 8.0]), "all",
        "progress snapped to 1 at decoded done")

    # --- combinations: per fold, each component's parameter is the one its family chose on that fold's training set
    def combo(name, online, done_key, fold_key, note=""):
        dr, fr = done_rows[done_key], fold_rows[fold_key]
        dk = "shift" if done_key[0] == "shift" else done_key[0]
        mode = fold_key[0]
        cv_recs = []
        for i, held in enumerate(folds):
            prm_d, prm_f = dr["chosen_per_fold"][i], dict(fr["chosen_per_fold"][i], mode=mode)
            cv_recs += [fix_combo(ctx, e, online, (dk, prm_d), prm_f) for e in eps if e["ep"] in held]
        ins = [fix_combo(ctx, e, online, (dk, dr["insample_params"]), dict(fr["insample_params"], mode=mode))
               for e in eps]
        r = {"name": name, "causal": online and done_key[0] != "shift", "objective": "all", "note": note,
             "cv": aggregate(cv_recs), "cv_obj": objective(cv_recs, "all"),
             "chosen_per_fold": [{"done": dr["chosen_per_fold"][i], "folds": fr["chosen_per_fold"][i]}
                                 for i in range(N_FOLDS)],
             "insample": aggregate(ins), "insample_obj": objective(ins, "all"),
             "insample_params": {"done": dr["insample_params"], "folds": fr["insample_params"]},
             "n_params": dr["n_params"] * fr["n_params"]}
        rows.append(r)
        c = r["cv"]
        print(f"{name:58s} cv[all] {r['cv_obj']:.2f} done |e| {c['done_median_abs']:.2f} 3rd "
              f"{c['third_median_signed']:+.1f} 4th {c['final_median_signed']:+.1f} acc {c['acc']:.3f}/{c['acc_excl_1s']:.3f}")

    for dkey in [("progress", True), ("p5", True), ("any", True)]:
        for fkey in [("shift", True), ("mindur", True)]:
            combo(f"combo: {dkey[0]} done + {fkey[0]} folds (online)", True, dkey, fkey)
    for dkey in [("progress", False), ("any", False), ("shift", False)]:
        combo(f"combo: {dkey[0]} done + shift folds (offline)", False, dkey, ("shift", False))

    # --- stage labeler ensemble (step 1), no fixes; plus its done error correlation with SARM2
    lab_eps = load_episodes(args.labeler, gold, done, has_probs=False)
    lab = {}
    for col in ("dec", "argmax"):
        recs = [score_episode(e, e[col]) for e in lab_eps]
        lab[{"dec": "stage_decoded", "argmax": "stage_pred"}[col]] = aggregate(recs)
    lab_err = {e["ep"]: score_episode(e, e["dec"]) for e in lab_eps}
    sarm_err = {e["ep"]: score_episode(e, e["dec"]) for e in eps}
    common = sorted(set(lab_err) & set(sarm_err))
    corr = {k: float(np.corrcoef([lab_err[ep][k] for ep in common], [sarm_err[ep][k] for ep in common])[0, 1])
            for k in ("done_err", "err3", "err4")}
    per_ep = pd.DataFrame({
        "labeler_done": [lab_err[ep]["done_err"] for ep in common], "sarm2_done": [sarm_err[ep]["done_err"] for ep in common],
        "labeler_third": [lab_err[ep]["err3"] for ep in common], "sarm2_third": [sarm_err[ep]["err3"] for ep in common],
        "labeler_final": [lab_err[ep]["err4"] for ep in common], "sarm2_final": [sarm_err[ep]["err4"] for ep in common],
    }, index=common).round(2)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"preds": args.preds, "labeler": args.labeler, "gold": args.gold, "done": args.done,
               "n_episodes": len(eps), "folds": folds, "clip_s": CLIP,
               "objectives": {"done": "mean clipped |done err|", "folds": "mean clipped |third err| + |final err|",
                              "all": "done + folds"},
               "rows": jsonable(rows), "labeler": lab, "labeler_vs_sarm2_corr": corr,
               "per_episode_baseline": per_ep.reset_index(names="episode").to_dict(orient="records")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    write_md(out / "summary.md", rows, lab, corr, folds, args)
    print(f"wrote {out}/summary.json, summary.md")


def fmt_row(name, causal, m):
    pm = lambda k: f"{m[k]:.3f}" if k in m else "-"   # noqa: E731
    return (f"| {name} | {'yes' if causal else 'no'} | {m['J_done']:.2f} / {m['J_folds']:.2f} / {m['J_all']:.2f} | "
            f"{m['done_median_abs']:.2f} | {m['done_mean_signed']:+.2f} | "
            f"{m['done_within_1s']:.0%} / {m['done_within_2s']:.0%} / {m['done_within_4s']:.0%} ({m['done_late_gt2s']}) | "
            f"{pm('after_done_mean')} / {pm('after_done_gap')} | "
            f"{m['third_median_signed']:+.1f} / {m['third_median_abs']:.1f} ({m['third_early_gt2s']}, {m['third_late_gt2s']}) | "
            f"{m['final_median_signed']:+.1f} / {m['final_median_abs']:.1f} ({m['final_early_gt2s']}) | "
            f"{m['acc']:.1%} | {m['acc_excl_1s']:.1%} | {pm('progress_mae')} |")


def short_params(p):
    if isinstance(p, dict):
        return ", ".join(f"{k}={short_params(v)}" for k, v in p.items())
    if isinstance(p, float):
        return f"{p:g}"
    return str(p)


def write_md(path, rows, lab, corr, folds, args):
    head = ("| fix | causal | J done / folds / all | done med abs err (s) | done mean signed (s) | "
            "done within 1/2/4 s (n > 2 s late) | after-done progress mean / mean abs(1-p) | "
            "third start med signed / abs (s) (n > 2 s early, late) | final start med signed / abs (s) (n > 2 s early) | "
            "acc every frame | acc excl 1 s | progress MAE |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|")
    L = [f"# Post-hoc fixes on {args.preds} (42 test episodes, labels {args.gold}, {args.done})", "",
         "Generated by `scripts/posthoc_fixes.py`. CV = 6-fold by episode (parameter chosen on 5 folds, scored on the "
         "held-out fold, held-out episodes pooled). In-sample = parameter tuned on all 42 test episodes (optimistic). "
         "J = selection objectives on the pooled episodes (mean |err| in s, clipped at 10 s; done, third+final fold "
         "starts, sum; lower is better); each family is tuned on its own J (in its section title). Causal = usable "
         "online (only past frames; latency allowed). Done fixes snap progress to 1.0 from the declared done. "
         "Labels are Claude's (VLM), not human-checked.", "",
         f"Folds: {folds}", "",
         "## All fixes ranked by CV J all (held-out)", "", head]
    L += [fmt_row(r["name"], r["causal"], r["cv"]) for r in sorted(rows, key=lambda r: r["cv"]["J_all"])]
    L += [""]
    groups = [("Baselines", lambda r: r["name"].startswith(("baseline", "snap"))),
              ("Done fixes (objective: done)", lambda r: r["name"].startswith("done")),
              ("Third / final fold fixes (objective: folds)", lambda r: r["name"].startswith("folds")),
              ("Decoder changes (objective: all)", lambda r: r["name"].startswith("decoder")),
              ("Combinations (objective: all; each component chosen per fold by its own family)",
               lambda r: r["name"].startswith("combo"))]
    for title, sel in groups:
        rs = sorted([r for r in rows if sel(r)], key=lambda r: r["cv_obj"])
        L += [f"## {title}", "", "CV (held-out):", "", head]
        L += [fmt_row(r["name"], r["causal"], r["cv"]) for r in rs]
        if any(r["n_params"] > 1 for r in rs):
            L += ["", "In-sample best (optimistic, tuned on the test set):", "", head]
            L += [fmt_row(r["name"], r["causal"], r["insample"]) for r in rs if r["n_params"] > 1]
            L += ["", "Chosen parameters (in-sample; per CV fold):", ""]
            for r in rs:
                if r["n_params"] > 1:
                    per = "; ".join(short_params(p) for p in r["chosen_per_fold"])
                    L.append(f"- {r['name']}: in-sample {short_params(r['insample_params'])}; folds: {per}")
        L.append("")
    L += ["## Stage labeler ensemble (es_v4_ens, step 1), no fixes", "", head]
    for k, m in lab.items():
        L.append(fmt_row(f"labeler {k}", False, m))
    L += ["", "Correlation of per-episode errors, labeler stage_decoded vs SARM2 stage_decoded: "
          + ", ".join(f"{k} {v:.2f}" for k, v in corr.items()), ""]
    path.write_text("\n".join(L))


if __name__ == "__main__":
    main()
