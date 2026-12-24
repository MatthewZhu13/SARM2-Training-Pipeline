"""Score the stage labeler's pause (hold) marks against Claude's, per labeler run x cutoff x split.

    .venv/bin/python scripts/score_holds.py --config configs/hqf_v6.yaml \
        --seed labels/claude_seed_v6.json --test labels/claude_test_v6.json \
        unweighted=v6pw1 weighted=v6 --out reports/holds_v6/summary

Each NAME=TAG reads runs/es_<TAG>_ens/episode_stage/predictions_{val,test}.parquet (scripts/label_stages.sh writes
both for a tag other than "end") and the share-matched cutoff from labels/hand_ens_all_<TAG>.json `_hold_meta.cutoff`
(pseudo.py --hold-share / episode_stage.hold_share; a run without one is scored at 0.5 only). Rows: run x cutoff
(0.5, share-matched) x split:
  val   the Claude-labeled seed episodes in the val split (--seed `_hold`, stages from the seed segments). These picked
        the labeler checkpoint (best decoded val stage accuracy), so they are slightly optimistic; use them to choose.
  test  the usable Claude test episodes (--test `_hold`, stages via gold.corrected_labels): the final, honest score.
Over the frames inside a reference fold stage: AUROC of p_hold (hold vs active; does not depend on the cutoff), and
for per-frame marks (p_hold > cutoff) and intervals (as pseudo.py writes them: >= 2 s inside a decoded fold stage)
precision / recall / F1 and the held share (fraction of those frames marked hold; Claude's is `ref_held`).
Writes <out>.csv and <out>.md. Labels are Claude's (a VLM), not human-checked.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sarm_pipeline.config import load_config  # noqa: E402
from sarm_pipeline.gold import corrected_labels  # noqa: E402
from sarm_pipeline.hold import auroc, hold_mask, hold_scores, hold_stage_names  # noqa: E402
from sarm_pipeline.labels import episode_labels  # noqa: E402


def seed_reference(preds: pd.DataFrame, seed: dict, names: list[str]) -> pd.DataFrame:
    """preds of the seed episodes with a `gold` column: the stage from the seed file's segments (dummy outside)."""
    keep = [ep for ep in preds["episode_index"].unique() if str(ep) in seed and not str(ep).startswith("_")]
    parts = []
    for ep in keep:
        d = preds[preds["episode_index"] == ep].sort_values("frame_index")
        f = d["frame_index"].to_numpy()
        stage, _ = episode_labels(int(f.max()) + 1, seed[str(ep)], names, np.ones(len(names)) / len(names), "linear")
        parts.append(d.assign(gold=stage[f]))
    return pd.concat(parts, ignore_index=True) if parts else preds.iloc[:0].assign(gold=[])


def hold_auroc(preds: pd.DataFrame, ref_hold: dict, fold_ids: list[int]) -> float | None:
    p_all, r_all = [], []
    for ep, d in preds.groupby("episode_index"):
        if str(ep) not in ref_hold:
            continue
        f = d["frame_index"].to_numpy()
        inside = np.isin(d["gold"].to_numpy(), fold_ids)
        r_all.append(hold_mask(int(f.max()) + 1, ref_hold[str(ep)])[f][inside])
        p_all.append(d["p_hold"].to_numpy()[inside])
    return auroc(np.concatenate(p_all), np.concatenate(r_all)) if p_all else None


def score(named: list[tuple[str, str]], cfg_path: str, seed_file: str, test_file: str, runs_dir: str = "runs",
          labels_dir: str = "labels") -> pd.DataFrame:
    cfg = load_config(cfg_path)
    names = list(cfg.stages.names)
    fold_ids = [names.index(n) for n in hold_stage_names(names, cfg.stages.get("hold_stages"))]
    seed, test = json.loads(Path(seed_file).read_text()), json.loads(Path(test_file).read_text())
    rows = []
    for name, tag in named:
        lab = Path(labels_dir) / f"hand_ens_all_{tag}.json"
        cut = (json.loads(lab.read_text()).get("_hold_meta") or {}).get("cutoff") if lab.exists() else None
        cutoffs = [("0.5", 0.5)] + ([("share", float(cut))] if cut is not None else [])
        for split in ("val", "test"):
            path = Path(runs_dir) / f"es_{tag}_ens" / "episode_stage" / f"predictions_{split}.parquet"
            if not path.exists():
                print(f"[score_holds] {name}: missing {path}, skipped")
                continue
            p = pd.read_parquet(path)
            if "p_hold" not in p:
                print(f"[score_holds] {name}: {path} has no p_hold (no hold head), skipped")
                continue
            if split == "val":
                ref, ref_hold = seed_reference(p, seed, names), seed.get("_hold", {})
            else:
                ref, _ = corrected_labels(p, test, n_stages=len(names))
                ref_hold = test.get("_hold", {})
            a = hold_auroc(ref, ref_hold, fold_ids)
            for cname, c in cutoffs:
                h = hold_scores(ref, ref_hold, fold_ids, threshold=c)
                if h is None:
                    continue
                row = {"run": name, "tag": tag, "split": split, "cutoff": cname, "cutoff_value": c,
                       "episodes": h["episodes"], "fold_frames": h["fold_frames"], "ref_held": h["ref_hold_frac"],
                       "auroc": a}
                for kind, short in (("per_frame", "frame"), ("intervals", "iv")):
                    for k, out in (("precision", "P"), ("recall", "R"), ("f1", "F1"), ("pred_hold_frac", "held")):
                        row[f"{short}_{out}"] = h[kind][k]
                rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(t: pd.DataFrame) -> str:
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)   # noqa: E731
    lines = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    lines += ["| " + " | ".join(fmt(r[c]) for c in t.columns) + " |" for _, r in t.iterrows()]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="NAME=TAG (runs/es_<TAG>_ens, labels/hand_ens_all_<TAG>.json)")
    ap.add_argument("--config", default="configs/hqf_v6.yaml")
    ap.add_argument("--seed", required=True, help="seed label file with `_hold` (val reference)")
    ap.add_argument("--test", required=True, help="test label file with `_hold` (test reference)")
    ap.add_argument("--out", required=True, help="output prefix; writes <out>.csv and <out>.md")
    args = ap.parse_args(argv)
    named = []
    for item in args.runs:
        name, sep, tag = item.partition("=")
        if not sep or not tag:
            raise SystemExit(f"bad run '{item}': need NAME=TAG")
        named.append((name, tag))
    t = score(named, args.config, args.seed, args.test)
    if t.empty:
        raise SystemExit("nothing to score")
    t = t.sort_values(["split", "run", "cutoff"], ascending=[False, True, True]).reset_index(drop=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t.round(4).to_csv(f"{args.out}.csv", index=False)
    md = (f"Labeler pause (hold) marks vs Claude's notes ({args.seed} val episodes / {args.test}); Claude labels, not "
          f"human-checked. Fold-stage frames only. frame_* = p_hold > cutoff; iv_* = >= 2 s intervals in a decoded "
          f"fold stage (what pseudo.py writes). held = share of fold frames marked; ref_held = Claude's. Val picked the "
          f"labeler checkpoints (slightly optimistic): choose on val, report test.\n\n"
          + to_markdown(t.drop(columns=["tag"])))
    Path(f"{args.out}.md").write_text(md)
    print(md)
    print(f"[score_holds] wrote {args.out}.csv, {args.out}.md")


if __name__ == "__main__":
    main()
