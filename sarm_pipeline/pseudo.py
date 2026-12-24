"""Build stage-label override files from the hand-label ensemble (GOLD.md).

    python -m sarm_pipeline.pseudo --config configs/hqf_pilot.yaml --runs es_end_s0 es_end_s1 es_end_s2

Writes two files in the cache's segments.json format, for `--set labels.segments_override=<file>`:
  labels/pseudo_end.json        train + val: the ensemble's decoded stages; hand-labeled episodes
                                (labels/hand_train_end.json) keep their hand labels.
  labels/hand_ens_all_end.json  the same plus the blind test labels (labels/test_gold_v3.json), so that
                                SARM2 evaluation scores progress and stage against the hand labels.
                                Training only ever reads train episodes, so test labels never reach a model.
Test episodes marked `unclear` keep the dataset's labels, unless the test file lists them in `_exclude_episodes`
(scripts/claude_to_recipe.py does): that list is copied into the --out-all file, and smoothness.py then marks those
episodes incomplete, so SARM2 leaves them out of training and evaluation.

Holds (runs trained on seed labels with `_hold`, so their predictions have p_hold): both files get `_hold`
({episode: [[start, end) frames]}, flat stage-aware progress, sarm_pipeline/hold.py). Ensemble episodes: p_hold > 0.5
for >= 2 s inside a decoded fold stage; hand-labeled (seed) episodes keep the hand file's `_hold`; test episodes (in
--out-all only) get the --gold file's `_hold`, for evaluation only, like their stages.

Hold cutoff by share (--hold-share, or config episode_stage.hold_share; default none = the 0.5 cutoff above):
  auto     the cutoff is chosen so that the share of decoded fold-stage time marked hold over the ensemble-labeled
           train/val episodes (not the seed episodes, never test) matches Claude's held share of fold-stage time over
           the seed episodes (--hand `_hold`; same >= 2 s, fold-stages-only rule as hold.prob_holds).
  <number> that share instead of Claude's.
Both files then get `_hold_meta` (cutoff, target share, shares at the cutoff and at 0.5); eval_task_end.py
--hold-cutoff reads the cutoff from it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import load_config
from .episode_stage import ensemble_predict, predictions_to_segments
from .hold import hold_stage_names, labeled_hold_share, predicted_hold_share, prob_holds, share_cutoff

FPS = 30


def gold_segments(gold: dict, lengths: dict[int, int], names: list[str]) -> dict:
    """test_gold `stages_s` ([start, end) seconds; last end may be 9999) -> segments format in frames."""
    out = {}
    for key, c in gold.items():
        if key.startswith("_") or c.get("unclear") or "stages_s" not in c:
            continue
        ep = int(key)
        starts = [int(s * FPS) for s, _ in c["stages_s"]]
        ends = starts[1:] + [min(int(c["stages_s"][-1][1] * FPS), lengths[ep])]
        out[ep] = [names[: len(starts)], starts, ends]
    return out


def choose_cutoff(share_opt, by_ep: dict, hand_all: dict, fold_ids: list[int], fold_names: list[str],
                  skip: set[str]) -> dict:
    """The p_hold cutoff for --hold-share (auto | number) over the ensemble-labeled episodes of by_ep ({episode str:
    (p_hold, stage_decoded)}; seed episodes in hand_all and `skip` left out). Returns the `_hold_meta` record."""
    hand = {k: v for k, v in hand_all.items() if not k.startswith("_")}
    if str(share_opt).lower() == "auto":
        if not hand_all.get("_hold"):
            raise ValueError("--hold-share auto needs a seed (--hand) file with `_hold`")
        held, fold = labeled_hold_share(hand, hand_all["_hold"], fold_names)
        target, source = held / fold, f"Claude's held share of fold-stage time over {len(hand_all['_hold'])} seed episodes"
    else:
        target, source = float(share_opt), "given"
    eps = [v for k, v in by_ep.items() if k not in hand and k not in skip]
    meta = {"rule": "p_hold cutoff chosen so that the share of decoded fold-stage time inside hold intervals (>= 2 s, "
                    "fold stages only, hold.prob_holds) over the ensemble-labeled train/val episodes (not seed, not "
                    "test) matches target_share", "target_share": round(target, 4), "target_from": source,
            "episodes": len(eps)}
    if not eps:
        meta.update(cutoff=0.5, note="no ensemble-labeled episode: kept the 0.5 cutoff")
    else:
        c, sh = share_cutoff(eps, fold_ids, target)
        meta.update(cutoff=round(c, 4), share_at_cutoff=round(sh, 4),
                    share_at_0_5=round(predicted_hold_share(eps, fold_ids, 0.5), 4))
    print(f"[pseudo] hold cutoff {meta['cutoff']} (target share {meta['target_share']}, {source}; "
          f"share at cutoff {meta.get('share_at_cutoff')}, at 0.5 {meta.get('share_at_0_5')}, {len(eps)} episodes)")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="episode-stage runs to ensemble")
    ap.add_argument("--hand", default="labels/hand_train_end.json")
    ap.add_argument("--gold", default="labels/test_gold_v3.json")
    ap.add_argument("--out", default="labels/pseudo_end.json")
    ap.add_argument("--out-all", default="labels/hand_ens_all_end.json")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. run_name=es_v4_ens (where setup "
                    "writes its run metadata; default the config's run_name)")
    ap.add_argument("--hold-share", default=None,
                    help="auto | <share>: pick the p_hold cutoff by share (see the module doc); default: config "
                         "episode_stage.hold_share, else the 0.5 cutoff")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    names = list(cfg.stages.names)

    preds = pd.concat([ensemble_predict(cfg, args.runs, s) for s in ("train", "val")], ignore_index=True)
    segs = {str(k): v for k, v in predictions_to_segments(preds, names).items()}
    hand_all = json.loads(Path(args.hand).read_text())
    hand = {k: v for k, v in hand_all.items() if not k.startswith("_")}
    segs.update(hand)
    # an episode the ensemble decodes as no stage at all (all "not started"/dummy, e.g. an aborted demo) has no
    # stage-aware progress label: leave it out of the label files and exclude it (load_cache would otherwise fall
    # back to the dataset's own labels for it, or fail on an empty entry)
    no_stage = sorted((k for k, v in segs.items() if not v[0]), key=int)
    for k in no_stage:
        del segs[k]
    hold, hold_meta = None, None
    if "p_hold" in preds:           # runs with a hold head
        fold_names = hold_stage_names(names, cfg.stages.get("hold_stages"))   # fold stages, or stages.hold_stages
        folds = [names.index(n) for n in fold_names]
        by_ep = {str(ep): (d["p_hold"].to_numpy(), d["stage_decoded"].to_numpy())
                 for ep, d in preds.sort_values(["episode_index", "frame_index"]).groupby("episode_index")}
        share_opt = args.hold_share if args.hold_share is not None else \
            (cfg.get("episode_stage") or {}).get("hold_share")
        cutoff = 0.5
        if share_opt is not None and str(share_opt).lower() not in ("none", "null", ""):
            hold_meta = choose_cutoff(share_opt, by_ep, hand_all, folds, fold_names, set(no_stage))
            cutoff = hold_meta["cutoff"]
        hold = {ep: prob_holds(p, st, folds, threshold=cutoff) for ep, (p, st) in by_ep.items()}
        hand_hold = hand_all.get("_hold", {})
        hold.update({k: hand_hold.get(k, []) for k in hand})
        hold = {k: hold[k] for k in sorted(segs, key=int)}
    meta = {"_notes": f"train+val stages from the ensemble of {args.runs}; {len(hand)} hand-labeled episodes "
                      f"from {args.hand} override it. Built by sarm_pipeline.pseudo."
                      + (f" No stage decoded, left out and excluded: {no_stage}." if no_stage else "")}
    if hold_meta is not None:
        meta["_hold_meta"] = hold_meta
    if hold is not None:
        meta["_hold"] = hold
        print(f"[pseudo] holds: {sum(len(v) for v in hold.values())} intervals, "
              f"{sum(b - a for v in hold.values() for a, b in v) / FPS:.0f} s in {sum(1 for v in hold.values() if v)} "
              f"of {len(hold)} episodes")
    Path(args.out).write_text(json.dumps({**meta, **segs}))

    index = pd.read_parquet(Path(cfg.cache_dir) / "index.parquet")
    lengths = dict(zip(index["episode_index"].astype(int), index["length"].astype(int)))
    gold = json.loads(Path(args.gold).read_text())
    test = {str(k): v for k, v in gold_segments(gold, lengths, names).items()}
    meta_all = {"_notes": meta["_notes"] + f" Test episodes from {args.gold} (evaluation only)."}
    if hold_meta is not None:
        meta_all["_hold_meta"] = hold_meta
    if hold is not None:
        gold_hold = gold.get("_hold", {})
        meta_all["_hold"] = {**hold, **{k: gold_hold.get(k, []) for k in test}}
    exclude = list(gold.get("_exclude_episodes", [])) + [int(k) for k in no_stage]
    if exclude:     # test episodes without a usable label (scripts/claude_to_recipe.py) and no-stage episodes:
        meta_all["_exclude_episodes"] = exclude     # smoothness.py lists them as incomplete
    if no_stage:
        print(f"[pseudo] no stage decoded, left out and excluded: {no_stage}")
    Path(args.out_all).write_text(json.dumps({**meta_all, **segs, **test}))
    print(f"[pseudo] {args.out}: {len(segs)} episodes ({len(hand)} hand); {args.out_all}: +{len(test)} test")


if __name__ == "__main__":
    main()
