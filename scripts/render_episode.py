"""Render one labeled episode as an MP4: top camera + the model's stage and progress, with the label for comparison.

    .venv/bin/python scripts/render_episode.py --run final_s42 --episode 541 --out reports/demo/ep541.mp4

Uses the run's per-frame test predictions (runs/<run>/eval_test/predictions.parquet): stage_decoded,
progress_pred, stage_label, progress_label. Frames come from the dataset's top-camera video.

Edited episodes (scripts/augment_episode.py): --timeline <timeline.parquet> takes each output frame's picture from the
per-row source_frame column (frame_index = edited time, not the video frame), the grey right answer (label of the frame
shown) from its stage_label / progress_label, and draws the plan steps from its segment column.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import av
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sarm_pipeline.config import load_config  # noqa: E402
from sarm_pipeline.vlm_label import open_dataset  # noqa: E402

COLORS = [(78, 121, 167), (242, 142, 43), (89, 161, 79), (176, 122, 161), (225, 87, 89), (140, 140, 140)]
SHORT = ["1 first fold (both arms)", "2 slide shirt closer", "3 second fold (both arms)", "4 third fold (one arm)",
         "5 final fold (one arm)", "done / outside the task"]
EXTRA_COLORS = [(237, 201, 72), (118, 183, 178), (156, 117, 95)]    # stages beyond the five (e.g. v6 finishing)
NOT_STARTED = "not started"     # the dummy class before a row's first stage (labels made with --not-started)


def stage_labels(names: list[str], short_names: list[str] | None = None) -> tuple[list[str], list[tuple]]:
    """(short label per class, colour per class) for the config's stage list, last = done / dummy. The five-stage
    list gives SHORT / COLORS; a later stage (v6 finishing) gets its own label and colour before done. Another task
    gives its labels in config stages.short_names (configs/box_v1.yaml)."""
    if short_names:
        if len(short_names) != len(names):
            raise ValueError(f"stages.short_names has {len(short_names)} entries for {len(names)} stages")
        colors = [(COLORS[:-1] + EXTRA_COLORS)[i % (len(COLORS) - 1 + len(EXTRA_COLORS))] for i in range(len(names))]
        return list(short_names) + SHORT[-1:], colors + COLORS[-1:]
    short, colors = SHORT[:-1][:len(names)], COLORS[:-1][:len(names)]
    for i, n in enumerate(names[len(short):]):
        short.append(f"{len(short) + 1} " + ("finishing (adjust)" if n.lower().startswith("finish") else n[:24]))
        colors.append(EXTRA_COLORS[i % len(EXTRA_COLORS)])
    return short + SHORT[-1:], colors + COLORS[-1:]


def stage_name(arr: np.ndarray, f: int, short: list[str] = SHORT) -> str:
    """Name of arr[f]; the dummy class before the row's first stage frame is Not started, after it done."""
    k = int(arr[f])
    if k == len(short) - 1 and not (arr[:f] < k).any():
        return NOT_STARTED
    return short[k]


def font(size: int):
    for f in ["/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=15, help="output frame rate (source is 30 fps; plays in real time)")
    ap.add_argument("--lerobot", action="store_true", help="also show the dataset's own dense_subtask stage labels")
    ap.add_argument("--preds", help="predictions parquet (default: runs/<run>/eval_test/predictions.parquet)")
    ap.add_argument("--stage-only", action="store_true", help="no progress (e.g. the stage estimator run alone)")
    ap.add_argument("--note", help="banner text drawn on every frame (e.g. SIMULATED)")
    ap.add_argument("--no-claude", action="store_true", help="hide the Claude labels (model vs LeRobot only; implies --lerobot)")
    ap.add_argument("--runs-dir", default="runs", help="where <run>/config.json (and the default predictions) live")
    ap.add_argument("--timeline", help="edited episode (scripts/augment_episode.py timeline.parquet): pictures by its "
                                       "source_frame column, labels and plan steps from it")
    args = ap.parse_args()
    args.lerobot = args.lerobot or args.no_claude
    cfg = load_config(Path(args.runs_dir) / args.run / "config.json", [])
    p = pd.read_parquet(args.preds or Path(args.runs_dir) / args.run / "eval_test" / "predictions.parquet")
    p = p[p["episode_index"] == args.episode].sort_values("frame_index").set_index("frame_index")
    if p.empty:
        raise SystemExit(f"episode {args.episode} is not in {args.run}'s test predictions")
    ds = open_dataset(cfg)
    pm = ds.pointer_map([args.episode], {"top": dict(cfg.dataset.cameras)["top"]}).iloc[0]
    path = ds.video_path(pm["video_key"], int(pm["chunk_index"]), int(pm["file_index"]))
    start, length = int(pm["video_start_frame"]), int(pm["length"])
    step = max(1, 30 // args.fps)
    tline = None
    if args.timeline:               # edited episode: output frame f shows source frame src[f]
        tline = pd.read_parquet(args.timeline)
        tline = tline[tline["episode_index"] == args.episode].sort_values("frame_index").reset_index(drop=True)
        if tline.empty:
            raise SystemExit(f"episode {args.episode} is not in {args.timeline}")
        src_length, length = length, len(tline)
        src = tline["source_frame"].to_numpy()
        seg = tline["segment"].to_numpy()
        seg_starts = np.r_[0, np.flatnonzero(seg[1:] != seg[:-1]) + 1]

    W, VH = 960, 540                                # canvas width, video height
    PH = 260 if args.lerobot else 230               # timeline panel height
    MH = 140 if args.lerobot else 110               # status strip height
    f_big, f_mid, f_small = font(26), font(20), font(15)
    short, colors = stage_labels(list(cfg.stages.names), cfg.stages.get("short_names"))
    dummy = len(short) - 1
    stage_pred = p["stage_decoded"].reindex(range(length)).ffill().bfill().astype(int).to_numpy()
    stage_lab = p["stage_label"].reindex(range(length)).ffill().bfill().astype(int).to_numpy()
    prog_pred = (p["progress_label"] if args.stage_only else p["progress_pred"]).reindex(range(length)).interpolate().bfill().ffill().to_numpy()
    prog_lab = p["progress_label"].reindex(range(length)).interpolate().bfill().ffill().to_numpy()
    if tline is not None:           # the right answer of every edited frame, exact (no interpolation across jumps)
        stage_lab = tline["stage_label"].to_numpy().astype(int)
        prog_lab = tline["progress_label"].to_numpy().astype(float)
        if args.stage_only:
            prog_pred = prog_lab
    stage_lr = None
    if args.lerobot:
        m = ds.episodes.loc[args.episode]
        full = list(cfg.stages.names)
        n_lr = length if tline is None else src_length
        stage_lr = np.full(n_lr, dummy)
        for nm, a, b in zip(m["dense_subtask_names"], m["dense_subtask_start_frames"], m["dense_subtask_end_frames"]):
            stage_lr[int(a):min(int(b), n_lr)] = full.index(nm)
        if tline is not None:
            stage_lr = stage_lr[src]
    rows = [("model", stage_pred)] + ([] if args.no_claude else [("Claude label", stage_lab)]) \
        + ([("LeRobot label", stage_lr)] if stage_lr is not None else [])

    # static timeline panel (stage bars + progress curves); the cursor is drawn per frame
    tl = Image.new("RGB", (W, PH), (250, 250, 250))
    d = ImageDraw.Draw(tl)
    x0, x1 = 120, W - 20
    X = lambda f: x0 + (x1 - x0) * f / max(length - 1, 1)
    for row, (lab, arr) in enumerate(rows):
        y = 10 + row * 28
        d.text((6, y + 3), lab, fill=(60, 60, 60), font=f_small)
        cut = np.r_[0, np.flatnonzero(np.diff(arr)) + 1, length]
        for a, b in zip(cut[:-1], cut[1:]):
            d.rectangle([X(a), y, X(b), y + 22], fill=colors[min(arr[a], dummy)])
    py0, py1 = 18 + len(rows) * 28, PH - 30
    d.text((10, py0), "progress", fill=(60, 60, 60), font=f_small)
    d.rectangle([x0, py0, x1, py1], outline=(200, 200, 200))
    curves = ((prog_pred, (42, 111, 219), 3),) if args.no_claude else ((prog_lab, (150, 150, 150), 2), (prog_pred, (42, 111, 219), 3))
    if args.stage_only:
        curves = ((prog_lab, (150, 150, 150), 2),)
        d.text((x0 + 8, py0 + 4), "progress model still training: grey = label progress only", fill=(90, 90, 90), font=f_small)
    for arr, col, wdt in curves:
        pts = [(X(f), py1 - (py1 - py0) * float(arr[f])) for f in range(0, length, 5)]
        d.line(pts, fill=col, width=wdt)
    for s in range(0, length // 30 + 1, 10):
        d.text((X(s * 30) - 8, py1 + 6), f"{s}s", fill=(120, 120, 120), font=f_small)
    if tline is None:
        d.text((x1 - 330, py0 + 4), "blue = model progress" if args.no_claude else "blue = model   grey = label", fill=(90, 90, 90), font=f_small)
    else:                           # plan steps: a tick and the step number at each start
        d.text((x1 - 420, py0 + 4), "blue = model   grey = right answer (label of frame shown)", fill=(90, 90, 90), font=f_small)
        for i, a in enumerate(seg_starts):
            d.line([X(a), py0, X(a), py1], fill=(205, 205, 205), width=1)
            d.text((X(a) + 3, py1 - 18), str(i + 1), fill=(110, 110, 110), font=f_small)

    out = av.open(args.out, "w")
    try:
        st = out.add_stream("libx264", rate=args.fps)
    except Exception:
        st = out.add_stream("mpeg4", rate=args.fps)
    st.width, st.height, st.pix_fmt = W, VH + MH + PH, "yuv420p"

    def frame_canvas(f: int, image: Image.Image) -> Image.Image:
        canvas = Image.new("RGB", (W, VH + MH + PH), (255, 255, 255))
        canvas.paste(image, (0, 0))
        dd = ImageDraw.Draw(canvas)
        dd.rectangle([0, VH, W, VH + MH], fill=(30, 30, 34))
        k, kl = int(stage_pred[f]), int(stage_lab[f])
        dd.rectangle([16, VH + 14, 36, VH + 34], fill=colors[k])
        dd.text((46, VH + 10), f"Model: {stage_name(stage_pred, f, short)}", fill=(255, 255, 255), font=f_big)
        if not args.no_claude:
            dd.text((46, VH + 46), f"Claude label: {stage_name(stage_lab, f, short)}" + ("" if k == kl else "  (differs)"),
                    fill=(190, 190, 190) if k == kl else (255, 190, 120), font=f_mid)
        if stage_lr is not None:
            kr = int(stage_lr[f])
            dd.text((46, VH + (46 if args.no_claude else 78)), f"LeRobot label: {stage_name(stage_lr, f, short)}" + ("" if k == kr else "  (differs)"),
                    fill=(190, 190, 190) if k == kr else (255, 140, 140), font=f_mid)
        bx0, bx1, by = 560, W - 24, VH + 20
        if not args.stage_only:
            dd.text((bx0, by - 4), f"progress {prog_pred[f]:.2f}", fill=(255, 255, 255), font=f_mid)
            dd.rectangle([bx0, by + 26, bx1, by + 50], outline=(120, 120, 120))
            dd.rectangle([bx0, by + 26, bx0 + (bx1 - bx0) * float(np.clip(prog_pred[f], 0, 1)), by + 50], fill=(42, 111, 219))
        if not args.no_claude and not args.stage_only:
            lx = bx0 + (bx1 - bx0) * float(np.clip(prog_lab[f], 0, 1))
            dd.line([lx, by + 22, lx, by + 54], fill=(220, 220, 220), width=3)
        if args.note:
            dd.rectangle([0, 0, 16 + 11 * len(args.note), 34], fill=(200, 40, 40))
            dd.text((8, 6), args.note, fill=(255, 255, 255), font=f_mid)
        dd.text((W - 120, 10), f"t = {f / 30:5.1f} s", fill=(255, 255, 255), font=f_mid, stroke_width=2, stroke_fill=(0, 0, 0))
        panel = tl.copy()
        ImageDraw.Draw(panel).line([X(f), 8, X(f), PH - 24], fill=(0, 0, 0), width=2)
        canvas.paste(panel, (0, VH + MH))
        if tline is not None:       # the plan step and the source time of the frame shown
            dd.text((46, VH + MH - 28), f"step {np.searchsorted(seg_starts, f, 'right')}/{len(seg_starts)}: {seg[f]}",
                    fill=(255, 225, 120), font=f_mid)
            dd.text((bx0, VH + MH - 28), f"shown: original t = {src[f] / 30:.1f} s", fill=(190, 190, 190), font=f_mid)
        return canvas

    def encode(canvas: Image.Image) -> None:
        for pkt in st.encode(av.VideoFrame.from_image(canvas)):
            out.mux(pkt)

    if tline is None:
        wanted = set(range(start, start + length, step))
    else:                           # source frames needed, decoded once (JPEG in memory), shown in edited order
        wanted = {start + int(src[f]) for f in range(0, length, step)}
        pics = {}
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        c.seek(int(start / ds.fps / s.time_base), stream=s, backward=True)
        for fr in c.decode(s):
            vf = round(float(fr.pts * s.time_base) * ds.fps)
            if vf >= start + (length if tline is None else src_length):
                break
            if vf not in wanted:
                continue
            if tline is None:
                encode(frame_canvas(vf - start, fr.to_image().resize((W, VH))))
            else:
                buf = io.BytesIO()
                fr.to_image().resize((W, VH)).save(buf, "JPEG", quality=95)
                pics[vf - start] = buf.getvalue()
    if tline is not None:
        have = np.array(sorted(pics))
        for f in range(0, length, step):          # a source frame the decoder skipped: the nearest decoded one
            sf = int(src[f]) if int(src[f]) in pics else int(have[np.abs(have - int(src[f])).argmin()])
            encode(frame_canvas(f, Image.open(io.BytesIO(pics[sf])).convert("RGB")))
    for pkt in st.encode():
        out.mux(pkt)
    out.close()
    acc = float((stage_pred == stage_lab).mean())
    extra = {"agreement_with_lerobot": round(float((stage_pred == stage_lr).mean()), 3),
             "claude_vs_lerobot": round(float((stage_lab == stage_lr).mean()), 3)} if stage_lr is not None else {}
    print(json.dumps({"episode": args.episode, "seconds": round(length / 30, 1), "stage_agreement": round(acc, 3), **extra,
                      "progress_mae": round(float(np.abs(prog_pred - prog_lab).mean()), 4), "out": args.out}))


if __name__ == "__main__":
    main()
