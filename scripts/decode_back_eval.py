"""Re-decode saved SARM2 predictions with the optional backward move (decode.ordered_viterbi back_penalty), offline.

    .venv/bin/python scripts/decode_back_eval.py [--runs final_v6nf_s42 final_v6nf_s43]
        [--augment reports/augment/final_v6nf_s42 reports/augment/final_v5_s42] [--done labels/claude_done_v5h.json]
        [--penalties none 5 20 80 160 200 320 400 640 1280] [--out reports/decode_back]

Penalties are eval.decode_back_penalty values, in stride-1 (30 fps) units: like evaluate.add_decoded, each episode's
value is divided by its stride (median frame_index step of that episode's rows) before ordered_viterbi, so the same
number means the same seconds of evidence at stride 1 and stride 5 (320 -> 64 per decoded frame at stride 5).

No model needed: decodes the per-frame probabilities p_ft_0..S (last = dummy) that eval saved, with the run's own
eval.decode switch / skip penalties (runs/<run>/config.json), exactly as evaluate.add_decoded does -> stage_decoded.
First checks that back_penalty None reproduces the saved stage_decoded and stage_alone_decoded exactly.

(a) Clean test episodes (runs/<run>/eval_test/predictions.parquet), at the saved stride (1) and subsampled to every
    5th frame (the stress test's stride): stage accuracy every frame and excluding +-1 s of a label change (evaluate.py's
    metric), backward moves per episode, episodes with any backward move, done-time error vs --done
    (scripts/eval_task_end.py's definition: end of the last decoded final-fold-or-later run (not dummy), + one stride,
    minus done_s; positive = late).
(b) Stress test (scripts/augment_episode.py outputs: predictions.parquet, segments.json), at its stride (5) and with
    every row repeated 5x (approximately stride 1): whether the decoded stage goes back after the failure (right
    answer: mid 2nd fold for the last 5 s) and how fast, whether it reaches the right stage; and whether it wrongly
    goes back below the 3rd fold during the regression (3rd fold backwards: right answer stays 3rd fold) / redo.

Writes <out>/summary.md, <out>/clean.csv, <out>/stress.csv. Hand-written notes go in <out>/notes.md (never written
by this script); summary.md ends with a copy of it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sarm_pipeline.decode import back_penalty_per_frame, ordered_viterbi  # noqa: E402
from sarm_pipeline.evaluate import _boundary_distance, _stage_metrics, final_fold_index  # noqa: E402

FPS = 30


def prob_cols(df: pd.DataFrame, prefix: str) -> list[str]:
    return sorted((c for c in df if c.startswith(prefix) and c[len(prefix):].isdigit()), key=lambda c: int(c[len(prefix):]))


def decode(df: pd.DataFrame, prefix: str, kw: dict, back: float | None) -> np.ndarray:
    """evaluate.add_decoded's loop for one probability source; df sorted by episode, frame. back: stride-1 units,
    divided by each episode's own stride (episode_stride)."""
    cols = prob_cols(df, prefix)
    out = np.empty(len(df), dtype=np.int64)
    for _, idx in df.groupby("episode_index").indices.items():
        per_frame = back_penalty_per_frame(back, episode_stride(df["frame_index"].to_numpy()[idx]))
        k = dict(kw, **({} if per_frame is None else {"back_penalty": per_frame}))
        out[idx] = ordered_viterbi(df.iloc[idx][cols].to_numpy(), **k)
    return out


def episode_stride(frames: np.ndarray) -> int:
    """Frames between an episode's predictions (median step; 1 for a single row)."""
    return max(1, int(round(float(np.median(np.diff(frames)))))) if len(frames) > 1 else 1


def chain_pos(dec: np.ndarray, dummy: int) -> np.ndarray:
    """Decoded classes -> chain position: dummy before the first stage -1, stage k = k, dummy after start = dummy."""
    started = np.maximum.accumulate(dec != dummy)
    return np.where(dec == dummy, np.where(started, dummy, -1), dec)


def back_moves(dec: np.ndarray, dummy: int) -> int:
    return int((np.diff(chain_pos(dec, dummy)) < 0).sum())


def run_decode_kw(run: str, runs_dir: Path) -> tuple[dict, list[str]]:
    cfg = json.loads((runs_dir / run / "config.json").read_text())
    d = (cfg.get("eval") or {}).get("decode") or {}
    kw = {"switch_penalty": float(d.get("switch_penalty", 5.0)), "skip_penalty": float(d.get("skip_penalty", 5.0))}
    return kw, list(cfg["stages"]["names"])


def subsample(df: pd.DataFrame, stride: int) -> pd.DataFrame:
    return df[df["frame_index"] % stride == 0].reset_index(drop=True) if stride > 1 else df


def repeat_rows(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Every row k times with frame_index f, f+1, ... f+k-1 (stride s -> s/k): approximates a finer stride."""
    out = df.loc[df.index.repeat(k)].reset_index(drop=True)
    out["frame_index"] = out["frame_index"] + np.tile(np.arange(k), len(df))
    return out


def clean_metrics(df: pd.DataFrame, dec: np.ndarray, names: list[str], done: dict, stride: int) -> dict:
    n_stages, dummy, final = len(names), len(names), final_fold_index(names)
    lab = df["stage_label"].to_numpy()
    sm = _stage_metrics(dec, lab, n_stages + 1, _boundary_distance(df) <= FPS)
    moves, errs = [], []
    f_all = df["frame_index"].to_numpy()
    for ep, idx in df.groupby("episode_index").indices.items():
        s, f = dec[idx], f_all[idx]
        moves.append(back_moves(s, dummy))
        if int(ep) in done:
            last = np.flatnonzero((s >= final) & (s < n_stages))
            errs.append(((f[last[-1]] + stride) / FPS if len(last) else np.nan) - done[int(ep)])
    e, mv = np.array(errs, dtype=float), np.array(moves)
    return {"acc_every_frame": sm["accuracy"], "acc_excl_1s": sm["accuracy_excl_1s_boundary"],
            "back_moves_per_ep": float(mv.mean()), "eps_with_back": int((mv > 0).sum()), "episodes": len(mv),
            "done_median_abs_s": float(np.nanmedian(np.abs(e))), "done_mean_signed_s": float(np.nanmean(e)),
            "done_late_gt2s": int(np.sum(e > 2)), "done_early_gt2s": int(np.sum(e < -2)),
            "done_missing": int(np.isnan(e).sum())}


def stress_metrics(df: pd.DataFrame, dec: np.ndarray, segs: dict, names: list[str]) -> list[dict]:
    dummy, final = len(names), final_fold_index(names)
    third = final - 1
    rows = []
    for ep, idx in df.groupby("episode_index").indices.items():
        f, s, lab = df["frame_index"].to_numpy()[idx], dec[idx], df["stage_label"].to_numpy()[idx]
        by = {g["kind"]: g for g in segs[str(ep)]}
        fail, reg, redo = by["failure"], by["regression"], by["redo"]
        inf = f >= fail["start"]
        right = int(np.bincount(lab[inf]).argmax())
        back_at = np.flatnonzero(inf & (s < final))
        right_at = np.flatnonzero(inf & (s == right))
        in_rr = (f >= reg["start"]) & (f < redo["end"])
        before_fail = ~inf
        rows.append({
            "episode": int(ep),
            "fail_start_s": round(fail["start"] / FPS, 2), "fail_len_s": round((fail["end"] - fail["start"]) / FPS, 2),
            "fail_right_stage": right,
            "fail_goes_back": bool(len(back_at)),
            "fail_back_after_s": round((f[back_at[0]] - fail["start"]) / FPS, 2) if len(back_at) else None,
            "fail_right_after_s": round((f[right_at[0]] - fail["start"]) / FPS, 2) if len(right_at) else None,
            "fail_acc": round(float((s[inf] == lab[inf]).mean()), 3),
            "regression_false_back": bool((s[in_rr] < third).any()),
            "back_moves_before_fail": back_moves(s[before_fail], dummy),
            "acc_every_frame": round(float((s == lab).mean()), 4),
        })
    return rows


def min_failure_s(df: pd.DataFrame, kw: dict, back: float | None, segs: dict, names: list[str],
                  steps=np.arange(0.5, 5.01, 0.5)) -> dict[int, float | None]:
    """Per episode: the shortest failure (episode cut that many seconds after the failure jump) after which the
    decoded stage goes back to before the final fold; None = not even with the whole failure."""
    final, out = final_fold_index(names), {}
    for ep, idx in df.groupby("episode_index").indices.items():
        e = df.iloc[idx]
        start = next(g for g in segs[str(ep)] if g["kind"] == "failure")["start"]
        out[int(ep)] = None
        for k in steps:
            cut = e[e["frame_index"] < start + k * FPS].reset_index(drop=True)
            s = decode(cut, "p_ft_", kw, back)
            if (s[cut["frame_index"].to_numpy() >= start] < final).any():
                out[int(ep)] = float(k)
                break
    return out


def parse_pen(v: str) -> float | None:
    return None if v.lower() in ("none", "null", "off") else float(v)


def fmt_pen(p: float | None) -> str:
    return "none" if p is None else f"{p:g}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="*", default=["final_v6nf_s42", "final_v6nf_s43"])
    ap.add_argument("--augment", nargs="*", default=["reports/augment/final_v6nf_s42", "reports/augment/final_v5_s42"])
    ap.add_argument("--done", default="labels/claude_done_v5h.json")
    ap.add_argument("--penalties", nargs="*", default=["none", "5", "20", "80", "160", "200", "320", "400", "640", "1280"])
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out", default="reports/decode_back")
    args = ap.parse_args()
    runs_dir, out = ROOT / args.runs_dir, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    pens = [parse_pen(p) for p in args.penalties]
    done = {int(k): v for k, v in json.loads((ROOT / args.done).read_text())["done_s"].items()}
    checks, clean_rows, stress_rows = [], [], []

    for run in args.runs:
        kw, names = run_decode_kw(run, runs_dir)
        df = pd.read_parquet(runs_dir / run / "eval_test" / "predictions.parquet")
        df = df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
        for prefix, col in (("p_ft_", "stage_decoded"), ("p_alone_", "stage_alone_decoded")):
            same = bool(np.array_equal(decode(df, prefix, kw, None), df[col].to_numpy()))
            checks.append(f"{run} eval_test {col}: back_penalty none reproduces the saved column "
                          f"{'exactly' if same else 'NOT exactly'} ({len(df)} frames, {kw})")
        for stride in (1, 5):
            d = subsample(df, stride)
            for p in pens:
                m = clean_metrics(d, decode(d, "p_ft_", kw, p), names, done, stride)
                clean_rows.append({"run": run, "stride": stride, "back_penalty": fmt_pen(p), **m})
                print(f"clean {run} stride {stride} back {fmt_pen(p)}: {m}", flush=True)

    for adir in args.augment:
        adir = ROOT / adir
        segs = json.loads((adir / "segments.json").read_text())
        run = segs["_meta"]["run"]
        kw, names = run_decode_kw(run, runs_dir)
        df = pd.read_parquet(adir / "predictions.parquet").sort_values(["episode_index", "frame_index"])
        df = df.reset_index(drop=True)
        stride = int(np.median(np.diff(df["frame_index"].to_numpy()[:50])))
        same = bool(np.array_equal(decode(df, "p_ft_", kw, None), df["stage_decoded"].to_numpy()))
        checks.append(f"{run} stress test stage_decoded: back_penalty none reproduces the saved column "
                      f"{'exactly' if same else 'NOT exactly'} ({len(df)} frames, stride {stride})")
        for label, d in ((f"stride {stride}", df), (f"rows x{stride} (~stride 1)", repeat_rows(df, stride))):
            for p in pens:
                shortest = min_failure_s(d, kw, p, segs, names)
                for r in stress_metrics(d, decode(d, "p_ft_", kw, p), segs, names):
                    stress_rows.append({"run": run, "rate": label, "back_penalty": fmt_pen(p), **r,
                                        "min_failure_s": shortest[r["episode"]]})

    clean, stress = pd.DataFrame(clean_rows), pd.DataFrame(stress_rows)
    clean.to_csv(out / "clean.csv", index=False)
    stress.to_csv(out / "stress.csv", index=False)
    notes = out / "notes.md"
    (out / "summary.md").write_text(summary(clean, stress, checks, args)
                                    + ("\n" + notes.read_text() if notes.exists() else ""))
    print(f"-> {out}/summary.md, clean.csv, stress.csv")


def short(x: pd.Series) -> str:
    v = [None if pd.isna(a) else a for a in x]
    ok = [a for a in v if a is not None]
    per = "/".join("-" if a is None else f"{a:g}" for a in v)
    return f"{np.median(ok):g} ({per})" if len(ok) == len(v) else f"- ({per})"


def summary(clean: pd.DataFrame, stress: pd.DataFrame, checks: list[str], args) -> str:
    L = ["# Backward moves in the stage decoder (offline re-decode)", "",
         "Generated by `scripts/decode_back_eval.py` (no model, no API). Labels are Claude's (a VLM), not human-checked.",
         "`back_penalty` = eval.decode_back_penalty: cost of stepping back to an earlier stage (decode.ordered_viterbi;",
         "plus skip_penalty per extra stage jumped; none = forward only, today's decoder), in stride-1 (30 fps) units:",
         "divided by the stride before decoding (320 -> 64 per decoded frame at stride 5), as evaluate.add_decoded does.", "", "## Reproduction check", ""] + [f"- {c}" for c in checks] + [""]
    L += ["## (a) Clean test episodes", "",
          "Stage accuracy of stage_decoded vs the run's test labels (every frame / excluding +-1 s of a label change);",
          "backward moves = decoded steps to an earlier stage (done -> stage counts); done error vs "
          f"`{args.done}` (eval_task_end.py: end of the last final-fold run; + = late).", ""]
    for (run, stride), g in clean.groupby(["run", "stride"], sort=False):
        L += [f"### {run}, stride {stride}", "",
              "| back_penalty | acc excl +-1 s | acc every frame | back moves / ep | eps with a back move | done median abs (s) | done mean (s) | >2 s late | >2 s early |",
              "|---|---|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            L.append(f"| {r.back_penalty} | {r.acc_excl_1s:.4f} | {r.acc_every_frame:.4f} | {r.back_moves_per_ep:.2f} | "
                     f"{r.eps_with_back}/{r.episodes} | {r.done_median_abs_s:.2f} | {r.done_mean_signed_s:+.2f} | "
                     f"{r.done_late_gt2s} | {r.done_early_gt2s} |")
        L.append("")
    L += ["## (b) Stress test (augment_episode.py: undone 3rd fold, redo, failure back to mid 2nd fold for 5 s)", "",
          "Per penalty: failure episodes whose decoded stage goes back (any stage before the final fold) / reaches the",
          "right stage (mid 2nd fold), median seconds after the failure jump (5 s available), accuracy over the failure;",
          "regression false back = decoded drops below the 3rd fold during the regression / redo (right answer stays",
          "3rd fold); back moves before the failure (all spurious); shortest failure = the episode cut 0.5, 1, ... 5 s",
          "after the jump, shortest cut whose decoding goes back (median, then per episode; the decoder sees the whole cut,",
          "so this is how long a failure must last to be decoded, not an online detection delay). Rows x5 = every",
          "stride-5 row repeated 5 times, an",
          "approximation of stride 1 (same probabilities, 5x the evidence per second).", ""]
    for (run, rate), g in stress.groupby(["run", "rate"], sort=False):
        L += [f"### {run}, {rate}", "",
              "| back_penalty | failure: goes back | reaches right stage | back after (s, median) | right after (s, median) | shortest failure decoded (s, median; per ep) | failure acc (mean) | regression false back | back moves before failure | acc every frame (mean) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for p, h in g.groupby("back_penalty", sort=False):
            n = len(h)
            ba, ra = h["fail_back_after_s"].dropna(), h["fail_right_after_s"].dropna()
            L.append(f"| {p} | {int(h.fail_goes_back.sum())}/{n} | {int(h.fail_right_after_s.notna().sum())}/{n} | "
                     f"{ba.median() if len(ba) else '-'} | {ra.median() if len(ra) else '-'} | {short(h.min_failure_s)} | "
                     f"{h.fail_acc.mean():.2f} | "
                     f"{int(h.regression_false_back.sum())}/{n} | {int(h.back_moves_before_fail.sum())} | "
                     f"{h.acc_every_frame.mean():.3f} |")
        L.append("")
    L += ["## Recommendation (automatic)", "",
          "Smallest value with no backward move on any clean decoding (all runs, both strides) that decodes every",
          "stress-test failure back (both rates) with no false or spurious back move there:", ""]
    c = clean.groupby("back_penalty", sort=False).agg(eps=("eps_with_back", "sum"))
    ok = stress.groupby("back_penalty", sort=False).agg(
        rec=("fail_right_after_s", lambda x: x.notna().all()), false_back=("regression_false_back", "sum"),
        spur=("back_moves_before_fail", "sum"))
    good = [p for p in c.index if p != "none" and c.loc[p, "eps"] == 0 and p in ok.index and ok.loc[p, "rec"]
            and ok.loc[p, "false_back"] == 0 and ok.loc[p, "spur"] == 0]
    if good:
        L.append(f"- back_penalty {min(good, key=float)} (values that qualify: {', '.join(good)}).")
    else:
        L.append("- no tested value does both.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
