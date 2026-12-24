"""Merge label-claude outputs into one file, optionally applying the done-note rule to the older ones.

    .venv/bin/python scripts/merge_claude_labels.py labels/vlm/claude_v4.json labels/vlm/claude_v5_new60.json \
        --out labels/vlm/claude_v5.json --done-note-fix labels/vlm/claude_v4.json

Writes <out> (+ <out stem>.frames.parquet when every input has one; otherwise a stale one is removed). The output
may not be one of the inputs. An episode may be usable (status ok/repaired, or has segments) in only one input; an
episode that only failed in one input and is usable in another takes the usable one's status/times/segments, and
its `_usage` adds up over the inputs (every call was paid for). `_times`, `_status`, `_usage`, `_errors` and an
input's own `_done_note_fix` are merged. `_meta` keeps the first input's settings (every input must have the same
stage list); `spent_usd` is the sum, `runs` the concatenation, and a setting that differs between inputs (prompt,
model, ...) becomes the list of the inputs' values. `sources` lists every input (file, sha256, prompt_sha256,
episodes, its own sources if it was a merged file).

--done-note-fix FILE (an input made with prompt v4, which had no done-note rule): prompt v5 says "if your note for a
frame says the shirt has its final folded outline, the label must be Done". This applies that rule to Claude's saved
notes, strictly: Done moves earlier to the first of the 3 frames before Claude's first Done frame whose note starts
with an unhedged "square" / "square shape" / "square outline" / "folded square" (no "forming", "-ish", "near",
"nearly", "rough", "into", "not"), provided that frame is past the final fold's first frame (the final fold keeps at
least one frame), every frame from it to the Done frame is final fold, no later note before Done is hedged, and no
note in between mentions lifting or laying a part over (a refold, which the rule's own "unless" keeps in the final
fold). Hedged notes ("nearly square", "square-ish", "square forming") are left alone: that shape is still being
folded. The episode's segments (last end frame), `_times.done_s` and the frames table's `decoded` column move
together; an episode whose segments or `_times` disagree with its frames table is left alone and reported. Every
change is listed in `_done_note_fix`. This is a rule applied to Claude's notes, not a new Claude answer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

FPS = 30
USABLE = ("ok", "repaired")
STRICT = re.compile(r"^(folded )?square( shape| outline)?\b(?!.*(forming|not|ish|into|nearly|near|rough))", re.I)
HEDGE = re.compile(r"forming|\bnot\b|ish\b|nearly|\bnear\b|rough|almost|changing", re.I)
REFOLD = re.compile(r"lift|refold|\b(laid|lays?|laying|fold(s|ed|ing)?|flip(s|ped|ping)?)\b[^,;.]*\bover\b", re.I)
LOOKBACK_S = 3
SETTINGS = ("model", "effort", "prompt_file", "prompt_sha256", "step_s", "size", "camera", "fallbacks", "decode")


def done_note_fix(data: dict, frames: pd.DataFrame) -> tuple[dict, pd.DataFrame, dict, list[str]]:
    """Returns (data, frames, changes, warnings) with Done moved per the strict note rule (copies, inputs untouched).
    Stage names come from `_meta.stages` (second last = final fold, last = done)."""
    stages = (data.get("_meta") or {}).get("stages")
    if not stages or len(stages) < 3:
        raise ValueError("--done-note-fix needs _meta.stages (not started, the stages, done)")
    final, done_name = stages[-2], stages[-1]
    data = json.loads(json.dumps(data))
    frames = frames.reset_index(drop=True)
    changes, warns = {}, []
    for ep, g in frames.groupby("episode_index"):
        key = str(int(ep))
        if key not in data or data.get("_status", {}).get(key) not in USABLE:
            continue
        g = g.sort_values("t_s")
        dec, notes, ts = g["decoded"].tolist(), g["note"].fillna("").astype(str).tolist(), g["t_s"].tolist()
        if done_name not in dec or final not in dec:
            continue
        di, fi = dec.index(done_name), dec.index(final)
        for i in range(max(fi + 1, di - LOOKBACK_S), di):     # past the final fold's first frame: never empties it
            if not (STRICT.search(notes[i].strip()) and all(d == final for d in dec[i:di])
                    and not any(HEDGE.search(n) for n in notes[i + 1:di])            # still forming later on
                    and not any(REFOLD.search(n) for n in notes[i + 1:di])):         # a refold: still final fold
                continue
            names, starts, ends = data[key]
            tm = data.get("_times", {}).get(key) or {}
            new_end = int(round(ts[i] * FPS))
            if (names[-1] != final or ends[-1] != int(round(ts[di] * FPS)) or tm.get("done_s") != ts[di]
                    or new_end <= starts[-1]):
                warns.append(f"episode {key}: segments/_times disagree with the frames table; left alone")
                break
            ends[-1] = new_end
            tm["done_s"] = float(ts[i])
            frames.loc[g.index[i:di], "decoded"] = done_name
            changes[key] = {"done_s_old": float(ts[di]), "done_s_new": float(ts[i]), "note": notes[i]}
            break
    return data, frames, changes, warns


def _add_usage(a: dict | None, b: dict | None) -> dict | None:
    """Sum two `_usage` entries of one episode (numbers add; other fields from b, the later/usable one)."""
    if not a or not b:
        return dict(b or a) if (a or b) else None
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)   # noqa: E731
    out = dict(a)
    for k, v in b.items():
        out[k] = round(out.get(k, 0) + v, 5) if num(v) and num(out.get(k, 0)) else v
    return out


def merge(inputs: list[tuple[str, dict, pd.DataFrame | None]]) -> tuple[dict, pd.DataFrame | None]:
    """inputs: (name, label-claude data, frames or None), in order. Returns (merged data, merged frames or None)."""
    merged = {"_meta": None, "_times": {}, "_status": {}, "_usage": {}, "_errors": {}, "_done_note_fix": {}}
    owner: dict[str, str] = {}          # episode -> input that supplies its labels
    frames_by_src, sources, metas = {}, [], []
    for name, data, frames in inputs:
        meta = data.get("_meta") or {}
        if not meta.get("stages"):
            raise ValueError(f"{name}: no _meta.stages")
        if metas and meta["stages"] != metas[0]["stages"]:
            raise ValueError(f"{name}: stage list differs from {inputs[0][0]}")
        metas.append(meta)
        status = data.get("_status", {})
        eps = {k for k in data if not k.startswith("_")} | set(status)
        usable = {k for k in eps if k in data or status.get(k) in USABLE}
        clash = usable & set(owner)
        if clash:
            raise ValueError(f"{name}: episodes already labeled in {owner[min(clash, key=int)]}: "
                             f"{sorted(clash, key=int)}")
        for k in sorted(eps, key=int):
            u = _add_usage(merged["_usage"].get(k), data.get("_usage", {}).get(k))   # every call was paid for
            if u is not None:
                merged["_usage"][k] = u
            if k in owner:              # usable earlier, failed here: keep the usable labels
                continue
            if k in usable:
                owner[k] = name
                merged["_errors"].pop(k, None)
            for part in ("_times", "_errors"):
                if k in data.get(part, {}):
                    merged[part][k] = data[part][k]
            if k in status:
                merged["_status"][k] = status[k]
            if k in data:
                merged[k] = data[k]
        merged["_done_note_fix"].update(data.get("_done_note_fix", {}))
        src = {"file": name, "prompt_sha256": meta.get("prompt_sha256"), "episodes": len(usable)}
        if meta.get("sources"):
            src["sources"] = meta["sources"]
        sources.append(src)
        if frames is not None:
            frames_by_src[name] = frames
    m = dict(metas[0])
    for k in SETTINGS:
        vals = [mt.get(k) for mt in metas]
        if any(v != vals[0] for v in vals):
            m[k] = vals
            print(f"warning: inputs differ in _meta.{k}; written as the list of the inputs' values", file=sys.stderr)
    m["spent_usd"] = round(sum(float(mt.get("spent_usd") or 0) for mt in metas), 4)
    m["runs"] = [r for mt in metas for r in mt.get("runs", [])]
    m["sources"] = sources
    m["note"] = "merged by scripts/merge_claude_labels.py; see sources and _done_note_fix"
    merged["_meta"] = m
    out_frames = None
    if len(frames_by_src) == len(inputs):
        parts = [f[f["episode_index"].astype(str).map(owner.get) == name] for name, f in frames_by_src.items()]
        out_frames = pd.concat([p for p in parts if len(p)] or parts[:1], ignore_index=True)
    return merged, out_frames


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", help="label-claude output json files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--done-note-fix", nargs="*", default=[], help="inputs to apply the strict done-note rule to")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out_frames = out.with_suffix(".frames.parquet")
    ins = [Path(p).resolve() for p in args.inputs]
    if len(set(ins)) != len(ins):
        sys.exit("an input is given twice")
    if out.resolve() in ins or out_frames.resolve() in {p.with_suffix(".frames.parquet") for p in ins}:
        sys.exit(f"--out {out} is an input")
    if (out.exists() or out_frames.exists()) and not args.force:
        sys.exit(f"refusing to overwrite {out} (use --force)")
    fix = {Path(p).resolve() for p in args.done_note_fix}
    if fix - set(ins):
        sys.exit(f"--done-note-fix files not among the inputs: {sorted(map(str, fix - set(ins)))}")

    loaded, shas = [], {}
    for path, p in zip(args.inputs, ins):
        data = json.loads(p.read_text())
        shas[path] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        fp = p.with_suffix(".frames.parquet")
        frames = pd.read_parquet(fp) if fp.exists() else None
        if frames is None:
            print(f"{path}: no {fp.name}; the merged frames table will not be written")
        if p in fix:
            if frames is None:
                sys.exit(f"--done-note-fix needs {fp}")
            data, frames, changes, warns = done_note_fix(data, frames)
            data["_done_note_fix"] = {**data.get("_done_note_fix", {}), **changes}
            for w in warns:
                print(f"{path}: {w}")
            print(f"{path}: done-note rule moved Done earlier in {len(changes)} episodes: "
                  + ", ".join(f"{k} {v['done_s_old']:g}->{v['done_s_new']:g}s" for k, v in changes.items()))
        loaded.append((path, data, frames))
    try:
        merged, frames = merge(loaded)
    except ValueError as e:
        sys.exit(str(e))
    for s in merged["_meta"]["sources"]:
        s["sha256"] = shas[s["file"]]
        s["done_note_fix"] = Path(s["file"]).resolve() in fix
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(merged, indent=1) + "\n")
    n = sum(1 for k in merged if not k.startswith("_"))
    cost = sum(u.get("cost_usd", 0) for u in merged["_usage"].values())
    print(f"{out}: {n} episodes from {len(loaded)} files (API cost in _usage ${cost:.2f}, "
          f"spent_usd ${merged['_meta']['spent_usd']:.2f})")
    if frames is not None:
        frames.to_parquet(out_frames)
        print(f"{out_frames}: {frames['episode_index'].nunique()} episodes")
    elif out_frames.exists():
        out_frames.unlink()
        print(f"removed stale {out_frames}")


if __name__ == "__main__":
    main()
