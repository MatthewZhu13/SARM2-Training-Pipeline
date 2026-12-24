"""Convert Claude API labels (`vlm_label label-claude` output) into the label files the GPU recipe reads.

    .venv/bin/python scripts/claude_to_recipe.py labels/vlm/claude_v4.json --tag v4
    .venv/bin/python scripts/claude_to_recipe.py labels/vlm/claude_v4.json --tag v5ns --not-started

Writes (never overwrites the old recipe files):
  labels/claude_seed_<tag>.json  seed labels for the stage labeler: train/val episodes, segments format at 30 fps
                                 (like labels/hand_train_end.json, with its `_protocol/_unclear/_notes/_task_end` keys)
  labels/claude_test_<tag>.json  test reference: every test episode of the split, `stages_s` in seconds
                                 (like labels/test_gold_v3.json), plus `_exclude_episodes` (see below)
  labels/claude_done_<tag>.json  task-done time per episode, `{"done_s": {ep: s}}` (like labels/done_times.json)

Seed vs test comes from the split file (config `split.file`, splits/hqf_v1.json): train/val episodes become seed
labels, test episodes the test reference, so a test episode can never reach a model. Only episodes whose `_status`
is ok or repaired are used; the others are printed with the reason. Every split test episode without a usable label
(failed, or not in the input) is written `unclear` (eval_task_end.py / gold.py leave it out) and listed in
`_exclude_episodes`; pseudo.py copies that list into the final label file and smoothness.py adds it to the
`incomplete` list, so SARM2 training and evaluation leave it out too. Without that, those episodes would silently
fall back to the dataset's own (old-convention) labels.

Who reads the `_` keys: none of the recipe code (every loader skips keys starting with `_`); they document the file.
`_unclear` is read only by `vlm_label.reference_stages` (score-claude). Here `_unclear` lists seed episodes that
were dropped (failed), `_notes` says why, and which seed episodes skip a stage.

Skipped stage (Claude saw no frame of it, e.g. first fold and slide done in one motion; `stage_starts_s` = None):
  - seed file: the stage is simply absent from the episode's names/starts/ends, exactly as label-claude wrote it.
    The stage labeler trains on it as is (labels.episode_labels assigns only the stages present; the ordered decoder
    can skip a stage). Downstream, smoothness.py counts the episode as `incomplete` (fewer stages than the config),
    so SARM2 does not train on it: the existing rule for any episode whose labels miss a stage, which keeps
    stage-aware progress labels free of a jump.
  - test file: `stages_s` keeps one entry per stage, because gold.py and pseudo.py read stage k from position k.
    The skipped stage is a zero-length interval [t, t] at the start of the next stage, and the entry gets
    `"skipped": [names]`. gold.corrected_labels then expects no frame of that stage, and pseudo.gold_segments writes
    a zero-length segment, which smoothness counts as present, so the episode stays in the SARM2 test set with a
    reference that has no frame of the skipped stage (its stage-aware progress label steps over that stage's share).
    Evaluation thus covers every test episode with a usable label; only training leaves such episodes out.

By default the first stage starts at frame 0 (not-started frames belong to it, as in the old files). With
--not-started it starts at Claude's first-touch frame instead (`_times[ep].start_s`, the end of "Not started",
rounded to a frame like every other boundary: round(s * 30)), in the seed and the test file: frames before it are
outside every stage, the shared dummy class with progress 0 (labels.episode_labels); the ordered decoder's
pre-start dummy state (decode.py) keeps them apart from done. If the first fold is skipped, the first present stage
starts there. The last stage ends at the done time; frames from done on are outside every stage (class dummy,
progress 1.0). An episode with no done time (done_s None) runs its last stage to the end of the episode and is left
out of the done file.

With --hold (needs the per-second notes, `<labels>.frames.parquet` next to the label file, or --frames) the seed and
test files get a `_hold` key: {episode: [[start_frame, end_frame), ...]}, the stretches inside a fold stage where
Claude's notes say the robot is clearly not folding (adjusting, pressing, rotating, releasing, ...; sarm_pipeline/
hold.py). Every used seed episode and every usable test episode is listed (an empty list = no hold). Stage-aware
progress stays flat there (labels.episode_labels); the stage labeler learns them (episode_stage.py) and pseudo.py
carries them into the final label file. Without --hold the output is exactly as before.

With --finishing (needs a config with stages.finishing, configs/hqf_v6.yaml, and the per-second notes) the final fold
ends at the last lay-over and a short finishing stage runs from there to done:
  last lay-over = the end of the last lay-over note inside Claude's final fold, i.e. the next note's frame. A lay-over
                  note names an explicit folding / laying action (is_layover: fold / folding, refold, lay / laying /
                  laid, lift, flip, tuck, "being folded/laid/...") and is not hold.is_hold; state-only notes ("square
                  forming", "nearly square", "arm on shirt", "folded, printed side up", "Shirt moved") and moves such
                  as "pulling edges" or "placing" do not count. Done stays Claude's first "Done" second (final outline).
  finishing     = [last lay-over, done) when that is >= 1 s; shorter (or no lay-over note) -> no finishing stage in that
                  episode, the final fold runs to done as before. Finishing is optional: a seed episode without it
                  simply lacks the name (like a skipped slide, but smoothness.py does not count it as incomplete), and a
                  test entry gets a zero-length pair [done, done] that is *not* listed in `skipped` and does not make the
                  episode unclear.
  `_last_fold_s` {episode: seconds} in the seed and test files and `last_fold_s` in the done file: the last lay-over
                  of every episode with a done time (= done when there is no finishing), kept for quality checks.
  Holds (--hold) are computed on the new segments: finishing is no fold stage, so it never holds, and final-fold
  holds lie before the last lay-over. Every usable episode needs a done time.
Without --finishing the output is exactly as before.
"""
from __future__ import annotations

import argparse
import re
import hashlib
import json
import statistics
import sys
from pathlib import Path

FPS = 30
ROOT = Path(__file__).resolve().parents[1]


def _sec(frame: int) -> int | float:
    """Frame -> seconds; an int when exact (the 1-fps labels always are), else the exact float."""
    return frame // FPS if frame % FPS == 0 else frame / FPS


def check_segments(ep: str, seg: list, names: list[str]) -> None:
    seg_names, starts, ends = seg
    if not seg_names or not (len(seg_names) == len(starts) == len(ends)):
        raise ValueError(f"episode {ep}: malformed segments {seg}")
    idx = [names.index(n) if n in names else -1 for n in seg_names]
    if -1 in idx or idx != sorted(set(idx)):
        raise ValueError(f"episode {ep}: stages {seg_names} are not config stages in order")
    if starts[0] != 0 or any(e != s for e, s in zip(ends[:-1], starts[1:])) or any(e < s for s, e in zip(starts, ends)):
        raise ValueError(f"episode {ep}: stages must start at frame 0 and follow each other: {seg}")


def first_touch_frame(ep: str, tm: dict | None, seg: list) -> int:
    """Claude's first-touch frame (end of "Not started"): round(start_s * 30), as segments_from_times rounds the
    other boundaries. Must fall inside the first labeled stage."""
    if not tm or tm.get("start_s") is None:
        raise ValueError(f"episode {ep}: --not-started needs _times[{ep}].start_s")
    f = int(round(float(tm["start_s"]) * FPS))
    if not 0 <= f < seg[2][0]:
        raise ValueError(f"episode {ep}: first touch at frame {f} is not inside the first stage {seg}")
    return f


def reference_entry(seg: list, names: list[str], optional: tuple[str, ...] = ()) -> dict:
    """Segments (frames) -> test_gold-style entry: one [start, end) seconds pair per config stage; a skipped stage is
    zero-length at the start of the next present stage (or at the last end if no stage follows). An absent `optional`
    stage (finishing) gets the same zero-length pair but is not listed in `skipped`."""
    by = {n: (s, e) for n, s, e in zip(*seg)}
    last_end = seg[2][-1]
    pairs, skipped = [], []
    for k, n in enumerate(names):
        if n in by:
            pairs.append(by[n])
            continue
        if n not in optional:
            skipped.append(n)
        nxt = next((by[m][0] for m in names[k + 1:] if m in by), last_end)
        pairs.append((nxt, nxt))
    entry = {"stages_s": [[_sec(s), _sec(e)] for s, e in pairs]}
    if pairs[-1][1] % FPS:      # ends at a non-whole second = the episode's end (no done): 9999 = "to the end", as in
        entry["stages_s"][-1][1] = 9999   # test_gold_v3 (a float end can lose the last frame to int() rounding)
    if skipped:
        entry["skipped"] = skipped
    return entry


# Explicit folding / laying actions (present tense, plus "laid": it names the lay-over itself). Bare "folded" is a state
# ("folded shirt", "folded, printed side up"); "fold" as a noun ("Finishing fold", "Fold nearly complete") counts.
_LAYOVER_RE = re.compile(r"\b(?:fold|folds|folding|refold\w*|re-fold\w*|lay|lays|laying|laid|lift|lifts|lifted|lifting|"
                         r"flip|flips|flipped|flipping|tuck|tucks|tucking)\b"
                         r"|\bbeing (?:\w+[/ ]+)*?(?:folded|laid|lifted|flipped)\b")


def is_layover(note: str | None) -> bool:
    """A final-fold note that names an explicit folding / laying action and is not a hold (hold.is_hold)."""
    from sarm_pipeline.hold import is_hold
    return bool(note) and not is_hold(note) and bool(_LAYOVER_RE.search(note.lower()))


def last_layover(frames: list[int], notes: list[str], seg: list, final: str, step: int = FPS) -> int | None:
    """End frame of the last lay-over note (is_layover) inside the `final` stage of seg: the next note's frame,
    clipped to the stage end. None when the stage is absent or has no lay-over note."""
    if final not in seg[0]:
        return None
    i = seg[0].index(final)
    s, e = seg[1][i], seg[2][i]
    fr = list(frames)
    nxt = fr[1:] + [fr[-1] + step] if fr else []
    act = [j for j, f in enumerate(fr) if s <= f < e and is_layover(notes[j])]
    return min(int(nxt[act[-1]]), e) if act else None


def add_finishing(seg: list, notes: tuple, final: str, finishing: str, min_frames: int = FPS) -> tuple[list, int]:
    """Segments with the final fold cut at the last lay-over and a finishing stage to the end of the final fold (done),
    when that is >= min_frames; else unchanged. Returns (segments, last lay-over frame; = done without finishing)."""
    names, starts, ends = list(seg[0]), list(seg[1]), list(seg[2])
    i = names.index(final)
    done = ends[i]
    lay = last_layover(*notes, seg, final)
    if lay is None or done - lay < min_frames or i != len(names) - 1:
        return [names, starts, ends], done
    ends[i] = lay
    return [names + [finishing], starts + [lay], ends + [done]], lay


def convert(data: dict, split: dict, names: list[str], source: str = "",
            not_started: bool = False, frame_notes: dict | None = None, finishing: str | None = None,
            finishing_notes: dict | None = None, hold_stages: list[str] | None = None,
            subject: str = "shirt") -> tuple[dict, dict, dict, list[str]]:
    """Returns (seed, test, done, messages). `data` = label-claude output, `split` = {"train", "val", "test"}.
    not_started: the first stage starts at Claude's first touch (start_s) instead of frame 0.
    frame_notes: {episode str: (frames, notes)} Claude's per-second notes; given, seed and test get a `_hold` key.
    finishing: the finishing stage name (last of `names`); the final fold ends at the last lay-over, from
    finishing_notes (same format as frame_notes).
    hold_stages: config stages.hold_stages (None = the fold stages, hold.hold_stage_names). subject: what the gripper
    touches in the `_protocol` text (config stages.subject; "shirt" for folding)."""
    status, times = data.get("_status", {}), data.get("_times", {})
    errors, meta = data.get("_errors", {}), data.get("_meta", {})
    trainval = {int(e) for e in split["train"]} | {int(e) for e in split["val"]}
    test_eps = [int(e) for e in split["test"]]
    msgs: list[str] = []
    seed_segs, seed_notes, seed_unclear = {}, {}, []
    test, done, usable, last_fold = {}, {}, {}, {}
    optional = (finishing,) if finishing else ()
    if finishing:
        from sarm_pipeline.hold import fold_stage_names
        if names[-1] != finishing:
            raise ValueError(f"finishing stage {finishing!r} must be the last config stage")
        final = fold_stage_names(names)[-1]
    for key in sorted({k for k in data if not k.startswith("_")} | set(status), key=int):
        st = status.get(key)
        if st in ("ok", "repaired") and key in data:
            check_segments(key, data[key], names)
            seg = data[key]
            if not_started:
                seg = [list(seg[0]), [first_touch_frame(key, times.get(key), seg)] + list(seg[1][1:]), list(seg[2])]
            if finishing:
                if (times.get(key) or {}).get("done_s") is None:
                    raise ValueError(f"episode {key}: --finishing needs a done time")
                if key not in (finishing_notes or {}):
                    raise ValueError(f"--finishing: no per-second notes for episode {key}")
                seg, lay = add_finishing(seg, finishing_notes[key], final, finishing)
                last_fold[key] = _sec(lay)
            usable[key] = seg
            continue
        msgs.append(f"drop {key}: status {st}" + (f" ({errors[key]})" if key in errors else ""))
        if int(key) in trainval:
            seed_unclear.append(int(key))
            seed_notes[key] = f"not used: Claude status {st}"

    for key, seg in usable.items():
        ep = int(key)
        if ep in trainval:
            seed_segs[key] = seg
            missing = [n for n in names if n not in seg[0] and n not in optional]
            notes = [f"skips {missing} (Claude saw no frame of it); kept as is"] if missing else []
            if status[key] == "repaired":
                notes.append("decoding repaired Claude's order")
            if notes:
                seed_notes[key] = "; ".join(notes)
        elif ep in test_eps:
            test[key] = reference_entry(seg, names, optional)
            if status[key] == "repaired":
                test[key]["note"] = "decoding repaired Claude's order"
            if test[key].get("skipped"):   # same rule as training (smoothness drops episodes missing a stage)
                test[key].update(unclear=True, note=f"skips {test[key]['skipped']}; excluded like training")
        else:
            msgs.append(f"drop {key}: not in the split")
            continue
        d = (times.get(key) or {}).get("done_s")
        if d is not None:
            done[key] = int(d) if float(d).is_integer() else float(d)

    exclude = []
    for ep in sorted(test_eps):
        key = str(ep)
        if key in test and not test[key].get("unclear"):
            continue
        if key in test:
            exclude.append(ep)
            continue
        why = f"claude status {status[key]}" if key in status else "not labeled by Claude"
        test[key] = {"unclear": True, "note": why}
        exclude.append(ep)
    for why in sorted({test[str(ep)].get("note", "") for ep in exclude}):
        eps = [ep for ep in exclude if test[str(ep)].get("note", "") == why]
        msgs.append(f"test episodes written unclear and excluded ({why}): {len(eps)} {eps}")

    prov = {"file": source, "model": meta.get("model"), "prompt_file": meta.get("prompt_file"),
            "prompt_sha256": meta.get("prompt_sha256"), "made_by": "scripts/claude_to_recipe.py",
            **({"not_started": True} if not_started else {}), **({"hold": True} if frame_notes is not None else {}),
            **({"finishing": finishing} if finishing else {})}
    fin_meta = {}
    if finishing:
        rule = ("Finishing (`" + finishing + "`): the final fold ends at the last lay-over = end of the last Claude note "
                "in the final fold that names an explicit folding / laying action (claude_to_recipe.is_layover: fold, "
                "refold, lay/laid, lift, flip, tuck; not a hold; state-only notes do not count); finishing runs from "
                "there to done (Claude's final outline) when >= 1 s, else the episode has no finishing. `_last_fold_s` "
                "= last lay-over, seconds (= done without finishing).")
        fin_meta = {"seed": {"_finishing_rule": rule, "_last_fold_s": {k: v for k, v in last_fold.items() if k in seed_segs}},
                    "test": {"_finishing_rule": rule, "_last_fold_s": {k: v for k, v in last_fold.items()
                                                                     if k in test and not test[k].get("unclear")}},
                    "done": {"_finishing_rule": rule}}
    hold_meta = {}
    if frame_notes is not None:
        from sarm_pipeline.hold import hold_stage_names, note_holds
        folds = hold_stage_names(names, hold_stages)
        keys = list(seed_segs) + [k for k in test if not test[k].get("unclear")]
        missing = [k for k in keys if k not in frame_notes]
        if missing:
            raise ValueError(f"--hold: no per-second notes for episodes {missing}")
        hold = {k: note_holds(*frame_notes[k], usable[k], folds) for k in sorted(keys, key=int)}
        rule = ("Hold = frames inside a fold stage where Claude's per-second notes are clearly not folding "
                "(sarm_pipeline/hold.py is_hold), runs of >= 2 notes; [start, end) frames. Stage-aware progress stays "
                "flat there.")
        if hold_stages is not None:
            rule = rule.replace("inside a fold stage", f"inside a hold stage ({', '.join(folds)})")
        hold_meta = {"_hold_rule": rule,
                     "seed": {k: v for k, v in hold.items() if k in seed_segs}, "test": {k: v for k, v in hold.items() if k not in seed_segs}}
    view = "1 fps top camera" + (" with the wrist views tiled underneath" if meta.get("camera_layout") else "")
    convention = (f"Claude API labels (vlm_label label-claude), {view}, blind; a stage starts on the first "
                  f"frame a gripper touches the {subject} to begin it (prompt v3+), "
                  + ("the first stage at Claude's first touch (_times start_s, --not-started): frames before it are "
                     "Not started, outside every stage (class dummy, progress 0)" if not_started
                     else "the first stage from frame 0"))
    seed = {"_protocol": convention, "_unclear": sorted(seed_unclear), "_notes": dict(sorted(seed_notes.items())),
            "_task_end": "Last stage ends at the task-done time (done file of the same tag); frames after are "
                         "outside every stage (progress 1.0).",
            "_source": prov,
            **({"_hold_rule": hold_meta["_hold_rule"], "_hold": hold_meta["seed"]} if hold_meta else {}),
            **fin_meta.get("seed", {}),
            **dict(sorted(seed_segs.items(), key=lambda kv: int(kv[0])))}
    test_out = {"_protocol": convention + "; skipped stage = zero-length [t, t] plus `skipped`",
                "_task_end": "stages_s last end = task-done time (done file of the same tag).",
                "_exclude_episodes": exclude, "_source": prov,
                **({"_hold_rule": hold_meta["_hold_rule"], "_hold": hold_meta["test"]} if hold_meta else {}),
                **fin_meta.get("test", {}),
                **dict(sorted(test.items(), key=lambda kv: int(kv[0])))}
    done_out = {"_protocol": "Task done = Claude's first `Done` frame (vlm_label label-claude, _times.done_s), "
                             "seconds; episodes without a done time are left out.",
                "_source": {k: v for k, v in prov.items() if k != "hold"},     # done times do not depend on holds
                **fin_meta.get("done", {}),
                "done_s": dict(sorted(done.items(), key=lambda kv: int(kv[0]))),
                **({"last_fold_s": dict(sorted(((k, v) for k, v in last_fold.items() if k in done),
                                               key=lambda kv: int(kv[0])))} if finishing else {})}
    return seed, test_out, done_out, msgs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("labels", help="label-claude output json")
    ap.add_argument("--tag", required=True, help="suffix of the output files, e.g. v4")
    ap.add_argument("--config", default="configs/hqf_pilot.yaml", help="stage names and split file")
    ap.add_argument("--out-dir", default="labels")
    ap.add_argument("--force", action="store_true", help="overwrite existing output files")
    ap.add_argument("--not-started", action="store_true",
                    help="start the first stage at Claude's first touch (start_s), not frame 0: frames before it are "
                         "Not started (class dummy, progress 0)")
    ap.add_argument("--hold", action="store_true",
                    help="add `_hold` (not-folding stretches inside fold stages, from Claude's per-second notes) to the "
                         "seed and test files")
    ap.add_argument("--finishing", action="store_true",
                    help="end the final fold at the last lay-over and add the config's stages.finishing stage up to "
                         "done (needs a config with stages.finishing, e.g. configs/hqf_v6.yaml)")
    ap.add_argument("--frames", help="per-second notes for --hold / --finishing (default: <labels>.frames.parquet)")
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_]+", args.tag) or args.tag == "end":
        sys.exit(f"--tag {args.tag!r}: letters, digits, _ only, and not 'end' (the original recipe's tag)")
    sys.path.insert(0, str(ROOT))
    from sarm_pipeline.config import load_config
    cfg = load_config(args.config, [])
    names = list(cfg.stages.names)
    split = json.loads(Path(cfg.split.file).read_text())
    src = Path(args.labels)
    data = json.loads(src.read_text())
    source = f"{src} (sha256 {hashlib.sha256(src.read_bytes()).hexdigest()[:16]})"
    finishing = None
    if args.finishing:
        finishing = cfg.stages.get("finishing")
        if not finishing:
            sys.exit(f"--finishing: {args.config} has no stages.finishing (use configs/hqf_v6.yaml)")
    notes = None
    if args.hold or args.finishing:
        import pandas as pd
        fr = pd.read_parquet(args.frames or str(src)[:-len(".json")] + ".frames.parquet")
        fr = fr.sort_values(["episode_index", "frame_index"])
        notes = {str(ep): (d["frame_index"].tolist(), d["note"].tolist()) for ep, d in fr.groupby("episode_index")}
    seed, test, done, msgs = convert(data, split, names, source, not_started=args.not_started,
                                     frame_notes=notes if args.hold else None, finishing=finishing,
                                     finishing_notes=notes, hold_stages=cfg.stages.get("hold_stages"),
                                     subject=cfg.stages.get("subject", "shirt"))
    val = {str(e) for e in split["val"]} & {k for k in seed if not k.startswith("_")}
    if not val:     # episode_stage keeps best.pt only with val episodes; the ensemble step loads best.pt
        sys.exit("no seed episode is in the val split: the stage labeler would save no best.pt")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: out / f"claude_{k}_{args.tag}.json" for k in ("seed", "test", "done")}
    old = {"hand_train_end.json", "test_gold_v3.json", "done_times.json", "hand_ens_all_end.json"}
    clash = [p for p in paths.values() if p.name in old or (p.exists() and not args.force)]
    if clash:
        sys.exit(f"refusing to overwrite {', '.join(map(str, clash))} (use --force for files of this script)")
    for k, obj in (("seed", seed), ("test", test), ("done", done)):
        paths[k].write_text(json.dumps(obj, indent=1) + "\n")
    for m in msgs:
        print(m)
    n_seed = sum(1 for k in seed if not k.startswith("_"))
    n_test = sum(1 for k, v in test.items() if not k.startswith("_") and "stages_s" in v)
    skip_seed = [k for k in seed if not k.startswith("_") and [n for n in names if n not in seed[k][0] and n != finishing]]
    skip_test = [k for k, v in test.items() if not k.startswith("_") and v.get("skipped")]
    print(f"{paths['seed']}: {n_seed} seed episodes ({len(skip_seed)} skip a stage: {skip_seed})")
    print(f"{paths['test']}: {n_test} of {len(split['test'])} test episodes labeled ({len(skip_test)} skip a stage: "
          f"{skip_test}); excluded {test['_exclude_episodes']}")
    print(f"{paths['done']}: {len(done['done_s'])} done times")
    if args.hold:
        for which, obj in (("seed", seed), ("test", test)):
            iv = [x for v in obj["_hold"].values() for x in v]
            print(f"hold ({which}): {len(iv)} intervals, {sum(b - a for a, b in iv) / FPS:.0f} s, in "
                  f"{sum(1 for v in obj['_hold'].values() if v)} of {len(obj['_hold'])} episodes")
    if finishing:
        seed_len = [v[2][-1] / FPS - v[1][-1] / FPS for k, v in seed.items()
                    if not k.startswith("_") and v[0][-1] == finishing]
        test_len = [v["stages_s"][-1][1] - v["stages_s"][-1][0] for k, v in test.items()
                    if not k.startswith("_") and not v.get("unclear") and v["stages_s"][-1][1] > v["stages_s"][-1][0]]
        for which, lens, obj in (("seed", seed_len, seed), ("test", test_len, test)):
            print(f"finishing ({which}): {len(lens)} of {len(obj['_last_fold_s'])} episodes, length (s) median "
                  f"{statistics.median(lens) if lens else 0:g}, max {max(lens, default=0):g}")
    if args.not_started:
        ns = [seed[k][1][0] / FPS for k in seed if not k.startswith("_")] + \
             [v["stages_s"][0][0] for k, v in test.items() if not k.startswith("_") and not v.get("unclear")]
        print(f"not started (s, seed + usable test episodes): n {len(ns)}, median {statistics.median(ns):g}, "
              f"max {max(ns):g}, zero {sum(1 for x in ns if x == 0)}")


if __name__ == "__main__":
    main()
