"""Score stage predictions including the task-done point (labels/test_gold_v3.json).

    .venv/bin/python scripts/eval_task_end.py runs/es_end_ens/episode_stage/predictions_test.parquet [more parquets]
        [--gold labels/test_gold_v3.json] [--done labels/done_times.json] [--config configs/hqf_pilot.yaml]
        [--hold-cutoff <number or label file with _hold_meta>]

--gold / --done score against another label set (e.g. labels/claude_test_v4.json, labels/claude_done_v4.json from
scripts/claude_to_recipe.py); the defaults are the files above.

--config gives the stage list (default configs/hqf_pilot.yaml; e.g. configs/hqf_v6.yaml with its finishing stage).

Per run: frame stage accuracy vs the labels (the last stage ends at done; after it = done/dummy), and the error of the
predicted done time (end of the last run of the final fold or a later stage, i.e. finishing) vs the label (done =
Claude's final outline). When the done file has `last_fold_s` (claude_to_recipe.py --finishing) also the last
lay-over error: end of the last decoded final-fold run vs last_fold_s.
When the predictions have p_hold (stage labeler with a hold head) and --gold has `_hold` (claude_to_recipe.py --hold):
hold vs active accuracy / F1 inside the gold fold stages (sarm_pipeline.hold.hold_scores), printed and saved as
<predictions>_hold.json next to the parquet. --hold-cutoff (a number, or a label file whose `_hold_meta.cutoff` was
set by pseudo.py --hold-share) adds the same scores at that p_hold cutoff (key `at_cutoff` in the json).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sarm_pipeline.gold import corrected_labels  # noqa: E402
from sarm_pipeline.config import load_config  # noqa: E402
from sarm_pipeline.hold import hold_scores, hold_stage_names  # noqa: E402

GOLD, DONE = "labels/test_gold_v3.json", "labels/done_times.json"
ap = argparse.ArgumentParser()
ap.add_argument("predictions", nargs="+")
ap.add_argument("--gold", default=GOLD)
ap.add_argument("--done", default=DONE)
ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs/hqf_pilot.yaml"))
ap.add_argument("--hold-cutoff", help="number, or a label file with `_hold_meta.cutoff` (pseudo.py --hold-share)")
args = ap.parse_args()
gold = json.load(open(args.gold))
done_file = json.load(open(args.done))
done = {int(k): v for k, v in done_file["done_s"].items()}
last_fold = {int(k): v for k, v in done_file.get("last_fold_s", {}).items()}
which = "v3" if args.gold == GOLD else args.gold
CFG = load_config(args.config)
NAMES = list(CFG.stages.names)
# holds are defined inside fold stages only (or the config's stages.hold_stages, e.g. configs/box_v1.yaml)
FOLD_IDS = [NAMES.index(n) for n in hold_stage_names(NAMES, CFG.stages.get("hold_stages"))]
FINAL = FOLD_IDS[-1]                                               # final fold (4); later stages = finishing
CUTOFF = None
if args.hold_cutoff:
    try:
        CUTOFF = float(args.hold_cutoff)
    except ValueError:
        CUTOFF = (json.load(open(args.hold_cutoff)).get("_hold_meta") or {}).get("cutoff")
for path in args.predictions:
    p = pd.read_parquet(path)
    k, dropped = corrected_labels(p, gold, n_stages=len(NAMES))
    acc = float((k["stage_decoded"] == k["gold"]).mean())
    errs, lerrs = [], []
    for ep, d in k.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        if ep not in done:
            continue
        s = d["stage_decoded"].to_numpy()
        f = d["frame_index"].to_numpy()
        last5 = np.flatnonzero((s >= FINAL) & (s < len(NAMES)))
        pred = (f[last5[-1]] + 1) / 30 if len(last5) else np.nan      # end of the final-fold (or finishing) run
        errs.append(pred - done[ep])
        if ep in last_fold:
            lf = np.flatnonzero(s == FINAL)
            lerrs.append(((f[lf[-1]] + 1) / 30 if len(lf) else np.nan) - last_fold[ep])
    e = np.array(errs)
    print(f"{path}\n  stage accuracy vs {which} (done-aware) labels: {acc:.3f}  ({k['episode_index'].nunique()} episodes)"
          f"\n  done-time error (s): median |err| {np.nanmedian(np.abs(e)):.1f}, mean signed {np.nanmean(e):+.1f}, "
          f"within 2 s {np.nanmean(np.abs(e) <= 2):.0%}, within 4 s {np.nanmean(np.abs(e) <= 4):.0%}")
    if lerrs:
        le = np.array(lerrs)
        print(f"  last lay-over error (s, end of final fold vs last_fold_s): median |err| {np.nanmedian(np.abs(le)):.1f}, "
              f"mean signed {np.nanmean(le):+.1f}, >2 s late {int(np.sum(le > 2))}, >2 s early {int(np.sum(le < -2))}, "
              f"missing {int(np.isnan(le).sum())} ({len(le)} episodes)")
    if "p_hold" in k and gold.get("_hold"):
        h = hold_scores(k, gold["_hold"], FOLD_IDS)
        if h and CUTOFF is not None:
            h["at_cutoff"] = hold_scores(k, gold["_hold"], FOLD_IDS, threshold=float(CUTOFF))
        if h:
            out = Path(path).with_name(Path(path).stem + "_hold.json")
            out.write_text(json.dumps(h, indent=1))
            print(f"  hold vs gold ({h['episodes']} episodes, fold-stage frames, gold held {h['ref_hold_frac']:.1%}): "
                  + ", ".join(f"{n} acc {h[n]['accuracy']:.3f} F1 {h[n]['f1']:.3f} (P {h[n]['precision']:.2f} "
                              f"R {h[n]['recall']:.2f}, held {h[n]['pred_hold_frac']:.1%})" for n in ("per_frame", "intervals"))
                  + f" -> {out}")
            if "at_cutoff" in h:
                c = h["at_cutoff"]
                print(f"  hold at cutoff {CUTOFF}: " + ", ".join(
                    f"{n} acc {c[n]['accuracy']:.3f} F1 {c[n]['f1']:.3f} (P {c[n]['precision']:.2f} R {c[n]['recall']:.2f}, "
                    f"held {c[n]['pred_hold_frac']:.1%})" for n in ("per_frame", "intervals")))
