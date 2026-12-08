"""Reproducible VLM stage + progress labels (no human labeling).

A pinned open-weights VLM (default Qwen/Qwen2.5-VL-7B-Instruct at a fixed revision) runs on the GPU box, so
client frames never leave it. Everything that decides the output is fixed and recorded in the label file:
model + revision, the prompt file (and its sha256), frame spacing, image size, greedy decoding.

stages    The model sees the whole episode as timestamped top-camera frames ("t=12s" + image, every
          `stage_step_s`) plus the stage list and boundary rule from the prompt file, and answers with the
          start time of every stage after the first. Answers are checked (JSON, right count, inside the
          episode, in order); out-of-order answers are sorted and marked `repaired`; unparseable ones are
          retried once, then marked failed.
progress  At keyframes (every `progress_step_s`) the model sees one frame and a checklist of stage results
          and answers which are done plus how far the current step is (0-1). Progress = shares of the done
          stages + share of the current stage x that fraction. It follows the scene, not the clock, so it
          can stay flat in a stall or drop after an undo.

    python -m sarm_pipeline.vlm_label label --config configs/hqf_pilot.yaml --prompt prompts/hqf_folding.yaml \
        --episodes test --out labels/vlm/hqf_test_qwen7b.json
    python -m sarm_pipeline.vlm_label compare --config configs/hqf_pilot.yaml \
        --vlm labels/vlm/hqf_test_qwen7b.json --ref labels/hand_ens_all.json --out reports/vlm/hqf_test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd
import yaml
from PIL import Image

from .config import Config, load_config

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
FPS = 30


# --- frames --------------------------------------------------------------------------------------
def open_dataset(cfg: Config):
    if cfg.dataset.get("format") == "v2.1":
        from .data import open_local
        return open_local(cfg)
    from .v3 import V3Dataset
    return V3Dataset(cfg.dataset.root)


def episode_frames(ds, ep: int, camera_key: str, step_s: float, size: int) -> list[tuple[float, Image.Image]]:
    """(seconds, image) every step_s of the episode, from one camera; pipeline time at 30 fps."""
    pm = ds.pointer_map([ep], {"cam": camera_key}).iloc[0]
    length = int(pm["length"])
    want_pipe = np.arange(0, length, max(1, int(round(step_s * FPS))))
    if "video_frames" in pm and isinstance(pm["video_frames"], list):
        native = np.asarray(pm["video_frames"])[want_pipe]
        vfps = int(pm["native_fps"])
    else:
        native = int(pm["video_start_frame"]) + want_pipe
        vfps = ds.fps
    wanted = {int(v): i for i, v in enumerate(native)}
    out: dict[int, Image.Image] = {}
    path = ds.video_path(pm["video_key"], int(pm["chunk_index"]), int(pm["file_index"]))
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        first, last = min(wanted), max(wanted)
        if first > 0:
            c.seek(int(first / vfps / s.time_base), stream=s, backward=True)
        for fr in c.decode(s):
            vf = round(float(fr.pts * s.time_base) * vfps)
            if vf > last:
                break
            if vf in wanted and wanted[vf] not in out:
                im = fr.to_image()
                im.thumbnail((size, size))
                out[wanted[vf]] = im
    return [(float(want_pipe[i]) / FPS, out[i]) for i in sorted(out)]


# --- model ---------------------------------------------------------------------------------------
class VLM:
    def __init__(self, model: str = MODEL, revision: str = REVISION, max_pixels: int = 320 * 240):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.name, self.revision = model, revision
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model, revision=revision, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
        self.proc = AutoProcessor.from_pretrained(model, revision=revision, min_pixels=64 * 28 * 28,
                                                  max_pixels=max_pixels)
        self.proc.tokenizer.padding_side = "left"
        self.torch = torch

    def option_probs(self, contents: list[list[dict]], letters: list[str]) -> np.ndarray:
        """Probability of each answer letter as the next token (softmax over just those letters)."""
        msgs = [[{"role": "user", "content": c}] for c in contents]
        texts = [self.proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        images = [[x["image"] for x in c if x["type"] == "image"] for c in contents]
        inputs = self.proc(text=texts, images=images, padding=True, return_tensors="pt").to("cuda")
        ids = [self.proc.tokenizer.encode(l, add_special_tokens=False)[0] for l in letters]
        with self.torch.no_grad():
            logits = self.model(**inputs).logits[:, -1, ids].float()
        return self.torch.softmax(logits, -1).cpu().numpy()

    def generate(self, contents: list[list[dict]], max_new_tokens: int = 160) -> list[str]:
        """One user turn per item: a list of {"type": "text"|"image", ...}. Greedy decoding."""
        msgs = [[{"role": "user", "content": c}] for c in contents]
        texts = [self.proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        images = [[x["image"] for x in c if x["type"] == "image"] for c in contents]
        inputs = self.proc(text=texts, images=images, padding=True, return_tensors="pt").to("cuda")
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


# --- prompts -------------------------------------------------------------------------------------
def stage_prompt(p: dict, frames: list[tuple[float, Image.Image]], strict: bool = False) -> list[dict]:
    names = [s["name"] for s in p["stages"]]
    lines = [p["task"], "", "The task has these stages, in this order:"]
    for i, s in enumerate(p["stages"], 1):
        lines.append(f"{i}. {s['name']} - starts when {s['starts_when']}; done when {s['result']}.")
    lines += ["", "Rule: " + p["rule"], "", f"Below are frames from the whole episode, one every "
              f"{frames[1][0] - frames[0][0]:.0f} s, each preceded by its time."]
    content = [{"type": "text", "text": "\n".join(lines)}]
    for t, im in frames:
        content += [{"type": "text", "text": f"t={t:.0f}s"}, {"type": "image", "image": im}]
    ask = (f"For stages 2 to {len(names)}, give the time in seconds at which each stage starts, using the "
           f"frame times above. Answer with JSON only, exactly like "
           f'{{"stage_starts_s": [{", ".join(["<number>"] * (len(names) - 1))}]}}')
    if strict:
        ask += ". Output nothing except that JSON object."
    return content + [{"type": "text", "text": ask}]


def progress_prompt(p: dict, t: float, im: Image.Image) -> list[dict]:
    lines = [p["task"], "", "Checklist of results, in order:"]
    for i, s in enumerate(p["stages"], 1):
        lines.append(f"{i}. {s['result']}")
    lines += ["", f"This is the frame at t={t:.0f}s. Which checklist results are already achieved in this frame, "
              "and how far along (0 to 1) is the work toward the first result that is not achieved yet?",
              'Answer with JSON only, like {"done": [true, false, ...], "current_fraction": 0.5}']
    return [{"type": "text", "text": "\n".join(lines[:-2])}, {"type": "image", "image": im},
            {"type": "text", "text": "\n".join(lines[-2:])}]


def state_prompt(p: dict, im: Image.Image) -> list[dict]:
    letters = "ABCDEFGHIJ"[:len(p["states"])]
    opts = "\n".join(f"{l}. {d}" for l, d in zip(letters, p["states"]))
    return [{"type": "text", "text": p["task"]}, {"type": "image", "image": im},
            {"type": "text", "text": f"{p['question']}\n{opts}\nAnswer with the letter only."}]


def label_frames(cfg: Config, prompt_path: str, episodes: list[int], out: str, step_s: float, size: int,
                 alpha: list[float] | None, model: str, revision: str, batch: int = 12,
                 switch_penalty: float = 5.0) -> None:
    """Per-frame multiple choice over shirt states -> ordered stage decoding + state-based progress."""
    from .decode import ordered_viterbi
    p = yaml.safe_load(Path(prompt_path).read_text())
    names = [s["name"] for s in p["stages"]]
    if names != list(cfg.stages.names):
        raise ValueError("prompt stage names must equal cfg.stages.names (same order)")
    n = len(names)
    if len(p["states"]) != n + 1:
        raise ValueError("need len(states) == number of stages + 1")
    letters = list("ABCDEFGHIJ"[:n + 1])
    alpha = np.asarray(alpha or [1.0 / n] * n, dtype=float)
    alpha = alpha / alpha.sum()
    level = np.r_[0.0, np.cumsum(alpha)]                     # progress when the first j results are achieved
    ds = open_dataset(cfg)
    cam = dict(cfg.dataset.cameras)["top"]
    vlm = VLM(model, revision)
    meta = {"method": "per-frame multiple choice + ordered decoding", "model": model, "revision": revision,
            "prompt_file": prompt_path, "prompt_sha256": hashlib.sha256(Path(prompt_path).read_bytes()).hexdigest(),
            "step_s": step_s, "image_size": size, "decoding": "next-token letter probabilities",
            "switch_penalty": switch_penalty, "stage_shares": alpha.round(4).tolist(),
            "created": time.strftime("%Y-%m-%d %H:%M")}
    segs, rows = {}, []
    for i, ep in enumerate(episodes):
        length = int(ds.episodes.loc[ep, "length"])
        frames = episode_frames(ds, ep, cam, step_s, size)
        probs = np.concatenate([vlm.option_probs([state_prompt(p, im) for _, im in frames[j:j + batch]], letters)
                                for j in range(0, len(frames), batch)])
        # state j (j results achieved) means the robot is working on stage j; all n achieved -> still the last stage
        stage_p = np.c_[probs[:, :n - 1], probs[:, n - 1] + probs[:, n], np.full(len(probs), 1e-6)]
        stage_p /= stage_p.sum(1, keepdims=True)
        dec = ordered_viterbi(stage_p, switch_penalty=switch_penalty, skip_penalty=switch_penalty)
        t = np.array([f[0] for f in frames])
        fr = np.round(t * FPS).astype(int)
        starts = {}
        for k in range(n):
            hit = np.flatnonzero(dec == k)
            if len(hit):
                starts[k] = 0 if k == int(dec[0]) else int(fr[hit[0]])
        ks = sorted(starts)
        b = [starts[k] for k in ks] + [length]
        segs[str(ep)] = [[names[k] for k in ks], b[:-1], b[1:]]
        prog = probs @ level
        for j in range(len(t)):
            rows.append({"episode_index": ep, "t_s": float(t[j]), "frame_index": int(fr[j]), "stage": int(dec[j]),
                         "progress": float(prog[j]), **{f"p_{l}": float(probs[j, q]) for q, l in enumerate(letters)}})
        print(f"[vlm] {i + 1}/{len(episodes)} episode {ep}: stage starts (s) "
              f"{[round(starts[k] / FPS, 1) for k in ks]}", flush=True)
    o = Path(out)
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps({"_meta": meta, "_status": {str(e): "ok" for e in episodes}, **segs}))
    pd.DataFrame(rows).to_parquet(o.with_suffix(".progress.parquet"))
    print(f"[vlm] -> {o}")


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def check_starts(obj: dict | None, n_stages: int, duration: float) -> tuple[list[float] | None, str]:
    if not obj or not isinstance(obj.get("stage_starts_s"), list):
        return None, "unparseable"
    v = obj["stage_starts_s"]
    if len(v) != n_stages - 1 or not all(isinstance(x, (int, float)) for x in v):
        return None, "wrong_count"
    v = [float(min(max(x, 0.0), duration)) for x in v]
    if v != sorted(v):
        return sorted(v), "repaired"
    return v, "ok"


# --- labeling ------------------------------------------------------------------------------------
def label(cfg: Config, prompt_path: str, episodes: list[int], out: str, stage_step_s: float, progress_step_s: float,
          size: int, alpha: list[float] | None, model: str, revision: str, batch: int = 8) -> None:
    p = yaml.safe_load(Path(prompt_path).read_text())
    names = [s["name"] for s in p["stages"]]
    if names != list(cfg.stages.names):
        raise ValueError("prompt stage names must equal cfg.stages.names (same order)")
    n = len(names)
    alpha = np.asarray(alpha or [1.0 / n] * n, dtype=float)
    alpha = alpha / alpha.sum()
    prior = np.r_[0.0, np.cumsum(alpha)[:-1]]
    ds = open_dataset(cfg)
    cam = dict(cfg.dataset.cameras)["top"]
    vlm = VLM(model, revision)
    meta = {"model": model, "revision": revision, "prompt_file": prompt_path,
            "prompt_sha256": hashlib.sha256(Path(prompt_path).read_bytes()).hexdigest(),
            "stage_step_s": stage_step_s, "progress_step_s": progress_step_s, "image_size": size,
            "decoding": "greedy", "stage_shares": alpha.round(4).tolist(), "created": time.strftime("%Y-%m-%d %H:%M")}
    segs, status, prog_rows, raw = {}, {}, [], {}
    for i, ep in enumerate(episodes):
        length = int(ds.episodes.loc[ep, "length"])
        duration = (length - 1) / FPS
        frames = episode_frames(ds, ep, cam, stage_step_s, size)
        ans = vlm.generate([stage_prompt(p, frames)])[0]
        starts, st = check_starts(parse_json(ans), n, duration)
        if starts is None:
            ans = vlm.generate([stage_prompt(p, frames, strict=True)])[0]
            starts, st = check_starts(parse_json(ans), n, duration)
            st = st if starts is None else st + "_retry"
        raw[str(ep)] = ans
        status[str(ep)] = st
        if starts is not None:
            b = [0] + [int(round(s * FPS)) for s in starts] + [length]
            keep = [(names[k], b[k], b[k + 1]) for k in range(n) if b[k + 1] > b[k]]
            segs[str(ep)] = [[x[0] for x in keep], [x[1] for x in keep], [x[2] for x in keep]]
        # progress keyframes
        kf = episode_frames(ds, ep, cam, progress_step_s, size)
        for j in range(0, len(kf), batch):
            chunk = kf[j:j + batch]
            outs = vlm.generate([progress_prompt(p, t, im) for t, im in chunk], max_new_tokens=60)
            for (t, _), o in zip(chunk, outs):
                obj = parse_json(o) or {}
                done = obj.get("done") if isinstance(obj.get("done"), list) else None
                frac = obj.get("current_fraction")
                ok = done is not None and len(done) == n and isinstance(frac, (int, float))
                d = 0
                if ok:
                    while d < n and bool(done[d]):          # count results achieved in order
                        d += 1
                    frac = float(min(max(frac, 0.0), 1.0))
                prog = float(prior[d] + alpha[d] * frac) if ok and d < n else (1.0 if ok else np.nan)
                prog_rows.append({"episode_index": ep, "t_s": t, "frame_index": int(round(t * FPS)),
                                  "n_done": d if ok else None, "current_fraction": frac if ok else None,
                                  "progress": prog, "parsed": ok, "raw": o})
        print(f"[vlm] {i + 1}/{len(episodes)} episode {ep}: stages {st} {starts}", flush=True)
    o = Path(out)
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps({"_meta": meta, "_status": status, "_raw": raw, **segs}))
    pd.DataFrame(prog_rows).to_parquet(o.with_suffix(".progress.parquet"))
    print(f"[vlm] -> {o} ({sum(v.startswith('ok') for v in status.values())} ok, "
          f"{sum('repaired' in v for v in status.values())} repaired, {sum(k not in segs for k in status)} failed)")


# --- comparison ----------------------------------------------------------------------------------
def _segments(path: str) -> dict[int, list]:
    return {int(k): v for k, v in json.loads(Path(path).read_text()).items() if not k.startswith("_")}


def _stage_per_frame(seg: list, length: int, names: list[str]) -> np.ndarray:
    lab = np.full(length, len(names))
    for nm, a, b in zip(*seg):
        lab[a:min(b, length)] = names.index(nm)
    return lab


def compare(cfg: Config, vlm_path: str, ref_path: str, out: str, alpha: list[float] | None = None) -> dict:
    from .labels import episode_labels
    names = list(cfg.stages.names)
    n = len(names)
    alpha = np.asarray(alpha or [1.0 / n] * n, dtype=float)
    alpha = alpha / alpha.sum()
    vlm, ref = _segments(vlm_path), _segments(ref_path)
    meta = json.loads(Path(vlm_path).read_text())
    status = meta.get("_status", {})
    index = pd.read_parquet(Path(cfg.cache_dir) / "index.parquet").set_index("episode_index")
    eps = [e for e in vlm if e in ref and e in index.index]
    errs = {k: [] for k in range(1, n)}
    acc = []
    for ep in eps:
        length = int(index.loc[ep, "length"])
        a, b = _stage_per_frame(vlm[ep], length, names), _stage_per_frame(ref[ep], length, names)
        acc.append(float((a == b).mean()))
        sa = {names.index(nm): s for nm, s in zip(vlm[ep][0], vlm[ep][1])}
        sb = {names.index(nm): s for nm, s in zip(ref[ep][0], ref[ep][1])}
        for k in range(1, n):
            if k in sa and k in sb:
                errs[k].append((sa[k] - sb[k]) / FPS)
    res = {"episodes_compared": len(eps), "labeled": len(status),
           "status": pd.Series(status).str.replace("_retry", "").value_counts().to_dict(),
           "frame_agreement": float(np.mean(acc)) if acc else None,
           "boundary_error_s": {names[k]: {"median_abs": float(np.median(np.abs(v))) if v else None,
                                           "median_signed": float(np.median(v)) if v else None,
                                           "within_2s": float(np.mean(np.abs(v) <= 2)) if v else None,
                                           "n": len(v)} for k, v in errs.items()}}
    pf = Path(vlm_path).with_suffix(".progress.parquet")
    if pf.exists():
        pr = pd.read_parquet(pf)
        pr = pr[pr["episode_index"].isin(eps) & pr["progress"].notna()]
        ref_p = []
        for _, r in pr.iterrows():
            ep = int(r["episode_index"])
            length = int(index.loc[ep, "length"])
            _, prog = episode_labels(length, tuple(ref[ep]), names, alpha, "stage_aware")
            ref_p.append(float(prog[min(int(r["frame_index"]), length - 1)]))
        pr = pr.assign(ref_progress=ref_p)
        res["progress"] = {"keyframes": len(pr), "parsed_share": float(pd.read_parquet(pf)["parsed"].mean()),
                           "mae_vs_ref": float((pr["progress"] - pr["ref_progress"]).abs().mean()),
                           "spearman_vs_ref": float(pr["progress"].rank().corr(pr["ref_progress"].rank())),
                           "share_drops_gt_0.1": float(pr.groupby("episode_index")["progress"]
                                                       .apply(lambda s: (s.diff() < -0.1).mean()).mean())}
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    if pf.exists():
        pr.to_parquet(o / "progress_vs_ref.parquet")
    (o / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["label", "label-frames", "compare"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--prompt")
    ap.add_argument("--episodes", default="test", help="test | val | train | all | comma list")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vlm")
    ap.add_argument("--ref")
    ap.add_argument("--stage-step-s", type=float, default=1.0)
    ap.add_argument("--progress-step-s", type=float, default=5.0)
    ap.add_argument("--size", type=int, default=336)
    ap.add_argument("--alpha-from", help="run whose label_stats.json stage_shares weight the progress checklist")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REVISION)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    alpha = None
    if args.alpha_from:
        alpha = json.loads((Path("runs") / args.alpha_from / "label_stats.json").read_text())["stage_shares"]
    if args.step == "compare":
        compare(cfg, args.vlm, args.ref, args.out, alpha)
        return
    if args.episodes in ("test", "val", "train"):
        eps = json.loads(Path(cfg.split.file).read_text())[args.episodes]
    elif args.episodes == "all":
        eps = [int(e) for e in pd.read_parquet(Path(cfg.cache_dir) / "index.parquet")["episode_index"]]
    else:
        eps = [int(x) for x in args.episodes.split(",")]
    if args.step == "label-frames":
        label_frames(cfg, args.prompt, eps, args.out, args.stage_step_s, args.size, alpha, args.model, args.revision)
        return
    label(cfg, args.prompt, eps, args.out, args.stage_step_s, args.progress_step_s, args.size, alpha,
          args.model, args.revision)


if __name__ == "__main__":
    main()
