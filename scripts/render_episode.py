"""Render one labeled episode as an MP4: top camera + the model's stage and progress, with the label for comparison.

    .venv/bin/python scripts/render_episode.py --run final_B_s42 --episode 541 --out reports/demo/ep541.mp4

Uses the run's per-frame test predictions (runs/<run>/eval_test/predictions.parquet): stage_decoded,
progress_pred, stage_label, progress_label. Frames come from the dataset's top-camera video.
"""
from __future__ import annotations

import argparse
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
    args = ap.parse_args()
    args.lerobot = args.lerobot or args.no_claude
    cfg = load_config(Path("runs") / args.run / "config.json", [])
    p = pd.read_parquet(args.preds or Path("runs") / args.run / "eval_test" / "predictions.parquet")
    p = p[p["episode_index"] == args.episode].sort_values("frame_index").set_index("frame_index")
    if p.empty:
        raise SystemExit(f"episode {args.episode} is not in {args.run}'s test predictions")
    ds = open_dataset(cfg)
    pm = ds.pointer_map([args.episode], {"top": dict(cfg.dataset.cameras)["top"]}).iloc[0]
    path = ds.video_path(pm["video_key"], int(pm["chunk_index"]), int(pm["file_index"]))
    start, length = int(pm["video_start_frame"]), int(pm["length"])
    step = max(1, 30 // args.fps)

    W, VH = 960, 540                                # canvas width, video height
    PH = 260 if args.lerobot else 230               # timeline panel height
    MH = 140 if args.lerobot else 110               # status strip height
    f_big, f_mid, f_small = font(26), font(20), font(15)
    n = len(names := SHORT)
    stage_pred = p["stage_decoded"].reindex(range(length)).ffill().bfill().astype(int).to_numpy()
    stage_lab = p["stage_label"].reindex(range(length)).ffill().bfill().astype(int).to_numpy()
    prog_pred = (p["progress_label"] if args.stage_only else p["progress_pred"]).reindex(range(length)).interpolate().bfill().ffill().to_numpy()
    prog_lab = p["progress_label"].reindex(range(length)).interpolate().bfill().ffill().to_numpy()
    stage_lr = None
    if args.lerobot:
        m = ds.episodes.loc[args.episode]
        full = list(cfg.stages.names)
        stage_lr = np.full(length, 5)
        for nm, a, b in zip(m["dense_subtask_names"], m["dense_subtask_start_frames"], m["dense_subtask_end_frames"]):
            stage_lr[int(a):min(int(b), length)] = full.index(nm)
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
            d.rectangle([X(a), y, X(b), y + 22], fill=COLORS[min(arr[a], 5)])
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
    d.text((x1 - 330, py0 + 4), "blue = model progress" if args.no_claude else "blue = model   grey = label", fill=(90, 90, 90), font=f_small)

    out = av.open(args.out, "w")
    try:
        st = out.add_stream("libx264", rate=args.fps)
    except Exception:
        st = out.add_stream("mpeg4", rate=args.fps)
    st.width, st.height, st.pix_fmt = W, VH + MH + PH, "yuv420p"
    wanted = set(range(start, start + length, step))
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        c.seek(int(start / ds.fps / s.time_base), stream=s, backward=True)
        for fr in c.decode(s):
            vf = round(float(fr.pts * s.time_base) * ds.fps)
            if vf >= start + length:
                break
            if vf not in wanted:
                continue
            f = vf - start
            canvas = Image.new("RGB", (W, VH + MH + PH), (255, 255, 255))
            canvas.paste(fr.to_image().resize((W, VH)), (0, 0))
            dd = ImageDraw.Draw(canvas)
            dd.rectangle([0, VH, W, VH + MH], fill=(30, 30, 34))
            k, kl = int(stage_pred[f]), int(stage_lab[f])
            dd.rectangle([16, VH + 14, 36, VH + 34], fill=COLORS[k])
            dd.text((46, VH + 10), f"Model: {names[k]}", fill=(255, 255, 255), font=f_big)
            if not args.no_claude:
                dd.text((46, VH + 46), f"Claude label: {names[kl]}" + ("" if k == kl else "  (differs)"),
                        fill=(190, 190, 190) if k == kl else (255, 190, 120), font=f_mid)
            if stage_lr is not None:
                kr = int(stage_lr[f])
                dd.text((46, VH + (46 if args.no_claude else 78)), f"LeRobot label: {names[kr]}" + ("" if k == kr else "  (differs)"),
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
            for pkt in st.encode(av.VideoFrame.from_image(canvas)):
                out.mux(pkt)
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
