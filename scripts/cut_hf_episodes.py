"""Download a public LeRobot v3 dataset's camera video and cut episodes into separate MP4s for viewing.

    .venv/bin/python scripts/cut_hf_episodes.py ETHRC/yams-carton-box-closing-mon-tom-mat --n 8 \
        --camera topdown --extra left_wrist right_wrist --out reports/box_preview/mon-tom-mat

v3 stores many episodes per video file; meta/episodes/*.parquet gives each episode's file and time range.
Downloads go to data/hf_cache/<repo>/ (only the files needed). --n 0 cuts every episode.
"""
import argparse
import subprocess
from pathlib import Path

import av
import numpy as np
import pandas as pd
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("repo")
ap.add_argument("--out", required=True)
ap.add_argument("--camera", default="topdown", help="main camera")
ap.add_argument("--extra", nargs="*", default=[], help="more cameras, shown small under the main one (e.g. left_wrist right_wrist)")
ap.add_argument("--n", type=int, default=8, help="episodes to cut, evenly spaced (0 = all)")
ap.add_argument("--width", type=int, default=640)
args = ap.parse_args()

dl = Path("data/hf_cache") / args.repo.replace("/", "__")
out = Path(args.out)
dl.mkdir(parents=True, exist_ok=True)
out.mkdir(parents=True, exist_ok=True)
base = f"https://huggingface.co/datasets/{args.repo}/resolve/main/"


def fetch(rel: str) -> Path:
    p = dl / rel
    if not p.exists() or p.stat().st_size == 0:
        p.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sfL", "-o", str(p), base + rel], check=True)
    return p


metas, i = [], 0
while True:                                            # meta/episodes/chunk-000/file-000.parquet, file-001, ...
    try:
        metas.append(pd.read_parquet(fetch(f"meta/episodes/chunk-000/file-{i:03d}.parquet")))
        i += 1
    except subprocess.CalledProcessError:
        break
e = pd.concat(metas).sort_values("episode_index").reset_index(drop=True)
picks = range(len(e)) if args.n <= 0 else sorted(set(np.linspace(0, len(e) - 1, args.n).round().astype(int)))
print(f"{args.repo}: {len(e)} episodes, cutting {len(picks)}")


def frames(cam: str, r, size) -> list:
    k = f"videos/observation.images.{cam}/"
    ci, fi = int(r[k + "chunk_index"]), int(r[k + "file_index"])
    t0, t1 = float(r[k + "from_timestamp"]), float(r[k + "to_timestamp"])
    src = fetch(f"videos/observation.images.{cam}/chunk-{ci:03d}/file-{fi:03d}.mp4")
    got = []
    with av.open(str(src)) as c:
        s = c.streams.video[0]
        c.seek(int(max(t0 - 1, 0) / s.time_base), stream=s, backward=True)
        for fr in c.decode(s):
            t = float(fr.pts * s.time_base)
            if t < t0:
                continue
            if t >= t1:
                break
            got.append(fr.to_image().resize(size))
    return got


W = args.width
H = W * 9 // 16
n_x = len(args.extra)
sw = W // max(n_x, 1)
sh = sw * 9 // 16
for j in picks:
    r = e.iloc[j]
    main = frames(args.camera, r, (W, H))
    extra = [frames(cam, r, (sw, sh)) for cam in args.extra]
    dur = len(main) / 30
    name = out / f"ep{int(r['episode_index']):03d}_{dur:.0f}s.mp4"
    with av.open(str(name), "w") as o:
        st = o.add_stream("libx264", rate=30)
        st.width, st.height, st.pix_fmt = W, H + (sh if n_x else 0), "yuv420p"
        for i, im in enumerate(main):
            canvas = Image.new("RGB", (st.width, st.height))
            canvas.paste(im, (0, 0))
            for x, fs in enumerate(extra):
                if fs:
                    canvas.paste(fs[min(i, len(fs) - 1)], (x * sw, H))
            for p in st.encode(av.VideoFrame.from_image(canvas).reformat(format="yuv420p")):
                o.mux(p)
        for p in st.encode():
            o.mux(p)
    print(" ", name)
