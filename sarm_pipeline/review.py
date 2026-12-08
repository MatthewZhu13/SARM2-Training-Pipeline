"""Score labels and the smooth filter against a person's review (reports/review/frames/index.html export).

    python -m sarm_pipeline.review --answers ~/Downloads/review_answers.json

Stage part: the reviewer's stage start times (blind) vs Claude labels (labels/test_gold_v2.json), the helper
stage labeler (es_hand_ens) and SARM2 (sarm_hand eval), as boundary error in seconds per stage.
Smooth part: the reviewer's smooth / not smooth vs the filter's status (reports/smoothness/hqf/smoothness.csv).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 30


def _starts_from_preds(path: str) -> dict[int, dict[int, float]]:
    out = {}
    if not Path(path).exists():
        return out
    d = pd.read_parquet(path).sort_values(["episode_index", "frame_index"])
    col = "stage_decoded"
    for ep, g in d.groupby("episode_index"):
        s, f = g[col].to_numpy(), g["frame_index"].to_numpy()
        out[int(ep)] = {int(k): float(f[s == k][0]) / FPS for k in range(1, 5) if (s == k).any()}
    return out


def score(answers: dict, gold_path: str, labeler: str, sarm: str, smooth_csv: str) -> dict:
    a = answers["answers"]
    man = answers["manifest"]
    gold = json.loads(Path(gold_path).read_text())
    sources = {"claude_labels": {int(k): {i: float(st) for i, (st, _) in enumerate(v["stages_s"]) if i > 0}
                                 for k, v in gold.items() if not k.startswith("_") and "stages_s" in v},
               "stage_labeler": _starts_from_preds(labeler), "sarm2": _starts_from_preds(sarm)}
    res = {"stages": {}, "smooth": {}}
    rows = []
    for ep in man["stage_episodes"]:
        r = a.get(f"stage_{ep}", {})
        if r.get("unclear") or not r:
            continue
        human = {k - 1: float(r[f"s{k}"]) for k in range(2, 6) if f"s{k}" in r}
        for name, src in sources.items():
            if ep in src:
                for k, t in human.items():
                    if k in src[ep]:
                        rows.append({"episode": ep, "source": name, "stage": k + 1, "error_s": src[ep][k] - t})
    st = pd.DataFrame(rows)
    if len(st):
        g = st.assign(abs_s=st.error_s.abs()).groupby(["source", "stage"])
        res["stages"] = {"episodes_reviewed": int(st.episode.nunique()),
                         "median_abs_error_s": g.abs_s.median().unstack().round(1).to_dict(orient="index"),
                         "median_signed_error_s": g.error_s.median().unstack().round(1).to_dict(orient="index"),
                         "within_2s": g.abs_s.apply(lambda x: float((x <= 2).mean())).unstack().round(2).to_dict(orient="index")}
    t = pd.read_csv(smooth_csv, index_col=0)
    sm = []
    for ep in man["smooth_episodes"]:
        r = a.get(f"smooth_{ep}", {})
        if r.get("verdict") in ("smooth", "not_smooth"):
            sm.append({"episode": ep, "human": r["verdict"], "filter": t.loc[ep, "status"],
                       "issues": ",".join(r.get("issues", [])), "flags": t.loc[ep, "flags"] if isinstance(t.loc[ep, "flags"], str) else ""})
    sm = pd.DataFrame(sm)
    if len(sm):
        cm = pd.crosstab(sm.human, sm["filter"])
        pass_ = sm["filter"] == "smooth"
        res["smooth"] = {"reviewed": len(sm), "confusion": cm.to_dict(),
                         "filter_smooth_but_human_not": sm[pass_ & (sm.human == "not_smooth")][["episode", "issues"]].to_dict(orient="records"),
                         "precision_of_smooth_list": float((sm[pass_].human == "smooth").mean()) if pass_.any() else None,
                         "recall_of_not_smooth": float((~pass_[sm.human == "not_smooth"]).mean()) if (sm.human == "not_smooth").any() else None}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--gold", default="labels/test_gold_v2.json")
    ap.add_argument("--labeler", default="runs/es_hand_ens/episode_stage/predictions_test.parquet")
    ap.add_argument("--sarm", default="runs/sarm_hand/eval_test/predictions.parquet")
    ap.add_argument("--smooth-csv", default="reports/smoothness/hqf/smoothness.csv")
    ap.add_argument("--out", default="reports/review/result.json")
    args = ap.parse_args()
    res = score(json.loads(Path(args.answers).read_text()), args.gold, args.labeler, args.sarm, args.smooth_csv)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
