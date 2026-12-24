"""Score stage-labeler test predictions against Claude test labels, one row per run (scripts/sweep_labeler.sh).

    python -m sarm_pipeline.labeler_score NAME=runs/<run>/episode_stage/predictions_test.parquet [...] \
        --gold labels/claude_test_v4.json --done labels/claude_done_v4.json --out reports/sweep_labeler_v4/summary

Writes <out>.csv and <out>.md and prints the table. Per run (column `stage_decoded`):
  acc / acc_excl_1s   frame stage accuracy vs the --gold labels, every frame and leaving out frames within 1 s of a
                      labeled stage change (labels rebuilt as in eval_task_end.py; `unclear` episodes left out;
                      after done = dummy, and before the first stage = dummy: Not started)
  done_*              done time = end of the last final-fold run, minus the --done time: median |err|, median and
                      mean signed, share within 2 s, episodes more than 1 s late (positive = late), episodes with
                      no final fold predicted (missing)
  start_<stage>_*     first predicted frame of the stage minus its labeled start (seconds; negative = early):
                      median signed for first fold (= first touch; 0 with labels that start at frame 0, the end of
                      Not started with claude_to_recipe.py --not-started) / slide / second / third / final fold;
                      for third and final also the share within 1 s and the number of episodes more than 1 s early;
                      a stage never predicted, or labeled as skipped (zero length), is left out of these
Another stage list (--config, e.g. configs/box_v1.yaml): start columns are named from the config's stages
(start_columns: stages.short_names' words or s1, s2, ...), and the within-1 s / early counts are for its last two
stages (third and final fold for folding).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import _boundary_distance
from .gold import corrected_labels

FPS = 30
STARTS = {0: "first", 1: "slide", 2: "second", 3: "third", 4: "final"}      # stage index -> column name
FOLDING_N = 5


def start_columns(n_stages: int, short_names: list[str] | None = None) -> dict[int, str]:
    """Stage index -> start column name: STARTS for the five folding stages (no short names given), else a slug of
    each short name ("1 fan into the box" -> "fan_into_the_box") or s1, s2, ..."""
    if short_names is None and n_stages == FOLDING_N:
        return dict(STARTS)
    out = {}
    for k in range(n_stages):
        nm = short_names[k] if short_names and k < len(short_names) else ""
        slug = "_".join(w for w in "".join(c if c.isalnum() else " " for c in nm.lower()).split() if not w.isdigit())
        out[k] = slug or f"s{k + 1}"
    return out


def score_predictions(preds: pd.DataFrame, gold: dict, done_s: dict[int, float], col: str = "stage_decoded",
                      n_stages: int = 5, fps: int = FPS, starts: dict[int, str] | None = None) -> dict:
    cols = starts if starts is not None else start_columns(n_stages)     # folding: STARTS
    late = [k for k in (n_stages - 2, n_stages - 1) if k >= 0]           # folding: third and final fold
    kept, dropped = corrected_labels(preds, gold, n_stages=n_stages)
    kept = kept.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    ok = (kept[col] == kept["gold"]).to_numpy()
    far = _boundary_distance(kept.assign(stage_label=kept["gold"])) > fps
    done_err, start_err = [], {k: [] for k in cols}
    for ep, d in kept.groupby("episode_index"):
        s, f = d[col].to_numpy(), d["frame_index"].to_numpy()
        if ep in done_s:
            last = np.flatnonzero(s == n_stages - 1)
            done_err.append((f[last[-1]] + 1) / fps - done_s[ep] if len(last) else np.nan)
        c = gold.get(str(ep), {})
        for k in cols:
            if "stages_s" not in c or k >= len(c["stages_s"]):
                continue
            a, b = c["stages_s"][k]
            hit = np.flatnonzero(s == k)
            if b > a and len(hit):                                  # labeled (not skipped) and predicted
                start_err[k].append(f[hit[0]] / fps - a)
    e = np.array(done_err, dtype=float)
    row = {"episodes": int(kept["episode_index"].nunique()), "dropped": len(dropped),
           "acc": float(ok.mean()), "acc_excl_1s": float(ok[far].mean()),
           "done_med_abs_s": float(np.nanmedian(np.abs(e))) if len(e) else np.nan,
           "done_med_signed_s": float(np.nanmedian(e)) if len(e) else np.nan,
           "done_mean_signed_s": float(np.nanmean(e)) if len(e) else np.nan,
           "done_within_2s": float(np.mean(np.abs(e) <= 2)) if len(e) else np.nan,
           "done_late_gt_1s": int(np.sum(e > 1)), "done_early_gt_1s": int(np.sum(e < -1)),
           "done_late_gt_3s": int(np.sum(e > 3)), "done_early_gt_3s": int(np.sum(e < -3)),
           "done_missing": int(np.isnan(e).sum())}
    for k, name in cols.items():
        v = np.array(start_err[k])
        row[f"start_{name}_med_s"] = float(np.median(v)) if len(v) else np.nan
    for k in late:
        v = np.array(start_err[k])
        row[f"start_{cols[k]}_within_1s"] = float(np.mean(np.abs(v) <= 1)) if len(v) else np.nan
        row[f"start_{cols[k]}_early_gt_1s"] = int(np.sum(v < -1))
    return row


def score_runs(named: list[tuple[str, str]], gold_file: str, done_file: str, config: str | None = None) -> pd.DataFrame:
    gold = json.loads(Path(gold_file).read_text())
    done = {int(k): float(v) for k, v in json.loads(Path(done_file).read_text())["done_s"].items()}
    kw = {}
    if config:                          # another stage list (default: the five folding stages)
        from .config import load_config
        st = load_config(config).stages
        kw = {"n_stages": len(st.names), "starts": start_columns(len(st.names), st.get("short_names"))}
    rows = [{"variant": name, **score_predictions(pd.read_parquet(path), gold, done, **kw), "predictions": path}
            for name, path in named]
    return pd.DataFrame(rows)


def to_markdown(t: pd.DataFrame) -> str:
    cols = [c for c in t.columns if c != "predictions"]
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)   # noqa: E731
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for _, r in t.iterrows()]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="NAME=predictions.parquet")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--done", required=True)
    ap.add_argument("--out", required=True, help="output prefix; writes <out>.csv and <out>.md")
    ap.add_argument("--config", help="stage list (default: the five folding stages), e.g. configs/box_v1.yaml")
    args = ap.parse_args()
    named = []
    for item in args.runs:
        name, sep, path = item.partition("=")
        if not sep or not Path(path).is_file():
            raise SystemExit(f"bad run '{item}': need NAME=<existing predictions parquet>")
        named.append((name, path))
    t = score_runs(named, args.gold, args.done, args.config)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.round(4).to_csv(f"{args.out}.csv", index=False)
    md = (f"Stage labeler sweep vs {args.gold} / {args.done} (Claude labels, not human-checked).\n"
          f"Start errors: predicted - labeled, seconds, negative = early. Done: positive = late.\n\n" + to_markdown(t))
    Path(f"{args.out}.md").write_text(md)
    print(md)
    print(f"[labeler_score] wrote {args.out}.csv, {args.out}.md")


if __name__ == "__main__":
    main()
