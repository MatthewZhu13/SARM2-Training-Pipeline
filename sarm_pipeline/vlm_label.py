"""Stage labels from the Claude API (no human labeling; public datasets only).

label-claude  One request per episode with every top-camera frame at 1 fps ("t=12s" text + stamped JPEG); Claude
              gives every frame one stage name (not started, the stages, done) through a strict tool; ordered
              decoding turns the names into segments. Key from .env. `--dry-run` writes the frames and requests
              to reports/vlm/<name>/dryrun without calling the API.
score-claude  Agreement with the earlier Claude labels (labels/test_gold_v3.json, labels/hand_train_end.json)
              plus a review page (reports/vlm/<name>/review.html).

    python -m sarm_pipeline.vlm_label label-claude --config configs/hqf_pilot.yaml \
        --prompt prompts/hqf_folding_claude.yaml --episodes 888,626,699,968,548 --out labels/vlm/claude_v3.json
    python -m sarm_pipeline.vlm_label score-claude --config configs/hqf_pilot.yaml \
        --labels labels/vlm/claude_v3.json --out reports/vlm/claude_v3
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import html
import io
import json
import math
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd
import yaml
from PIL import Image

from .config import Config, load_config

FPS = 30

# --- frames --------------------------------------------------------------------------------------
def open_dataset(cfg: Config):
    """v2.1 sources, several sessions (dataset.sessions) or one v3.0 root (data.open_dataset)."""
    from .data import open_dataset as _open
    return _open(cfg)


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


def tile_frames(main: list[tuple[float, Image.Image]], extras: list[list[tuple[float, Image.Image]]]
                ) -> list[tuple[float, Image.Image]]:
    """One picture per time: the main camera on top, the extra cameras side by side underneath, each scaled to
    main width / len(extras) (two 640x480 wrist frames under a 640x480 top frame -> 640x720). Times missing from any
    camera are left out."""
    by = [dict(x) for x in extras]
    out = []
    for t, im in main:
        if not all(t in b for b in by):
            continue
        w = im.width // max(len(by), 1)
        row = [b[t].convert("RGB").resize((w, max(1, round(b[t].height * w / b[t].width)))) for b in by]
        h = max((r.height for r in row), default=0)
        canvas = Image.new("RGB", (im.width, im.height + h))
        canvas.paste(im.convert("RGB"), (0, 0))
        for i, r in enumerate(row):
            canvas.paste(r, (i * w, im.height))
        out.append((t, canvas))
    return out


def prompt_frames(ds, ep: int, cam_keys: list[str], step_s: float, size: int) -> list[tuple[float, Image.Image]]:
    """Frames as the prompt's `cameras` asks: the first camera alone (size = longest side), or with the others tiled
    underneath (tile_frames)."""
    main = episode_frames(ds, ep, cam_keys[0], step_s, size)
    if len(cam_keys) == 1:
        return main
    return tile_frames(main, [episode_frames(ds, ep, k, step_s, size) for k in cam_keys[1:]])


# --- label files -------------------------------------------------------------------------------
def _segments(path: str) -> dict[int, list]:
    return {int(k): v for k, v in json.loads(Path(path).read_text()).items() if not k.startswith("_")}


# --- Claude API labeler --------------------------------------------------------------------------
CLAUDE_MODEL = "claude-opus-5-5"
# USD per million tokens: (input, output, cache read). Thinking is billed as output; cache writes (5-min TTL) cost
# 1.25x input. From the claude-api skill (2026-12-21). Fallback models are priced too; unknown models get the
# highest price so the cost cap never undercounts.
CLAUDE_PRICES = {"claude-opus-5-5": (4.0, 20.0, 0.20), "claude-opus-5": (5.0, 25.0, 0.50),
                 "claude-opus-4-8": (5.0, 25.0, 0.50)}
CACHE_WRITE = 1.25
# Images per request: 600 on 1M-context models (100 on 200k ones). With more than 20 images a stricter per-image
# size limit applies; images of at most 3000 px per side always pass.
# Source: platform.claude.com/docs/en/build-with-claude/vision ("Request limits").
MAX_IMAGES = 600
MAX_SIDE = 3000
CHUNK_FRAMES = 250         # most frames per request (keeps notes + labels well under max_tokens); <= MAX_IMAGES
MAX_TOKENS = 64000
FALLBACK_ATTEMPTS = 2      # with fallbacks: a declined attempt (billed if it declines mid-stream) + the fallback model
# Only public datasets may go to the API (CLAUDE.md rule: client data stays on the GPU box).
# ETHRC/: the public ETH Robotics Club box-closing sessions (Hugging Face, LeRobot v3.0; configs/box_v1.yaml).
PUBLIC_REPO_PREFIXES = ("lerobot/", "ETHRC/")
FALLBACK_BETA = "server-side-fallback-2026-07-01"   # refusal fallback: fallbacks="default" (claude-api skill)
TOOL_NAME = "label_frames"
JPEG_QUALITY = 85
DECODE = {"chosen_prob": 0.9, "switch_penalty": 1.0, "skip_penalty": 1.0}


def load_claude_prompt(path: str, names: list[str]) -> dict:
    """The prompt's `stages`: a not-started name, cfg.stages.names in order, a done name (what Claude answers)."""
    p = yaml.safe_load(Path(path).read_text())
    st = p.get("stages")
    if (not isinstance(st, list) or len(st) != len(names) + 2 or st[1:-1] != list(names)
            or len(set(st)) != len(st) or not all(isinstance(x, str) and x for x in st)):
        raise ValueError("prompt `stages` must be: a not-started name, cfg.stages.names (same order), a done name")
    return p


def _fmt_t(t: float) -> str:
    return f"{round(t, 2):g}"


def stamp_jpeg(im: Image.Image, t: float) -> bytes:
    """JPEG with "t=12s" printed in the top-left corner."""
    from PIL import ImageDraw, ImageFont
    im = im.convert("RGB")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=max(16, im.width // 32))
    x0, y0, x1, y1 = draw.textbbox((0, 0), f"t={_fmt_t(t)}s", font=font)
    draw.rectangle((0, 0, x1 - x0 + 12, y1 - y0 + 12), fill="black")
    draw.text((6 - x0, 6 - y0), f"t={_fmt_t(t)}s", fill="white", font=font)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def claude_tool(stages: list[str]) -> dict:
    note = {"type": "object", "additionalProperties": False, "required": ["t", "note"],
            "properties": {"t": {"type": "number"}, "note": {"type": "string"}}}
    lab = {"type": "object", "additionalProperties": False, "required": ["t", "stage"],
           "properties": {"t": {"type": "number"}, "stage": {"type": "string", "enum": list(stages)}}}
    return {"name": TOOL_NAME, "strict": True,
            "description": "Submit one note and one stage name per frame, in frame order, with each frame's time.",
            "input_schema": {"type": "object", "additionalProperties": False, "required": ["frame_notes", "labels"],
                             "properties": {"frame_notes": {"type": "array", "items": note},
                                            "labels": {"type": "array", "items": lab}}}}


def check_public(cfg: Config) -> None:
    """Refuse anything but public Hugging Face datasets (CLAUDE.md: client data stays on the GPU box and only
    public datasets go to outside services such as the Claude API). With dataset.sessions every session's repo_id
    must pass (and the single dataset.repo_id is ignored: the sessions are what is read)."""
    sessions = cfg.dataset.get("sessions") or []
    repos = [str((s or {}).get("repo_id") or "") for s in sessions] if sessions else \
        [str(cfg.dataset.get("repo_id") or "")]
    bad = [r for r in repos if not r.startswith(PUBLIC_REPO_PREFIXES)]
    if cfg.dataset.get("format") == "v2.1" or bad:
        raise ValueError(f"label-claude only sends public datasets to the Claude API (CLAUDE.md: client data stays on "
                         f"the GPU box). repo_id(s) {bad or repos}, format={cfg.dataset.get('format')!r}; allowed: "
                         f"repo_id starting with {PUBLIC_REPO_PREFIXES}, not the local v2.1 format.")


def claude_request(p: dict, times: list[float], jpegs: list[bytes], duration: float, model: str, effort: str,
                   max_tokens: int, fallback: bool, every_s: float | None = None) -> dict:
    """Keyword arguments for client.beta.messages.stream: a system prompt that is the same for every episode
    (cached), then the frame count / spacing / episode length, then t= text + image per frame. every_s is set for
    an interleaved chunk (frames every_s seconds apart over the whole episode)."""
    fill = {"{n}": str(len(times)), "{duration}": f"{duration:.0f}", "{every}": _fmt_t(every_s or 1.0)}
    intro = p["intro" if every_s is None else "intro_chunk"]
    for k, val in fill.items():
        intro = intro.replace(k, val)
    content = [{"type": "text", "text": intro}]
    for t, jpg in zip(times, jpegs):
        content += [{"type": "text", "text": f"t={_fmt_t(t)}s"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": base64.standard_b64encode(jpg).decode()}}]
    content.append({"type": "text", "text": p["ask"]})
    req = {"model": model, "max_tokens": max_tokens, "thinking": {"type": "adaptive"},
           "output_config": {"effort": effort}, "tools": [claude_tool(p["stages"])],
           "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
           "system": [{"type": "text", "text": p["system"], "cache_control": {"type": "ephemeral"}}],
           "messages": [{"role": "user", "content": content}]}
    if fallback:
        req.update(betas=[FALLBACK_BETA], fallbacks="default")
    return req


def check_labels(inp: dict, times: list[float], stages: list[str]) -> tuple[tuple[list[str], list[str]] | None,
                                                                             list[str]]:
    """(stage names, notes) and a list of problems; exactly one note and one stage per frame, at the frame times."""
    if not isinstance(inp, dict):
        return None, ["the tool input is not an object"]
    problems = []
    want = ", ".join(_fmt_t(t) for t in times)
    for key, field in (("frame_notes", "note"), ("labels", "stage")):
        items = inp.get(key)
        if not isinstance(items, list) or not all(isinstance(x, dict) for x in items):
            problems.append(f"{key} must be a list of objects")
            continue
        if len(items) != len(times):
            problems.append(f"{key} has {len(items)} entries; there are {len(times)} frames (t = {want})")
            continue
        bad = [i for i, (x, t) in enumerate(zip(items, times))
               if not isinstance(x.get("t"), (int, float)) or abs(float(x["t"]) - t) > 0.01]
        if bad:
            problems.append(f"{key}: times do not match the frame times at entries {bad[:5]}; "
                            f"entry i must have t = the i-th frame time ({want})")
        if key == "labels":
            wrong = [i for i, x in enumerate(items) if x.get(field) not in stages]
            if wrong:
                problems.append(f"labels: entries {wrong[:5]} do not have one of the stage names "
                                + ", ".join(f'"{x}"' for x in stages))
        elif any(not isinstance(x.get(field), str) for x in items):
            problems.append("frame_notes: every entry needs a note string")
    if problems:
        return None, problems
    return ([x["stage"] for x in inp["labels"]], [x["note"] for x in inp["frame_notes"]]), []


def _price(model: str | None) -> tuple[float, float, float]:
    return CLAUDE_PRICES.get(model or "", max(CLAUDE_PRICES.values()))


def new_usage() -> dict:
    return {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
            "cost_usd": 0.0, "calls": 0, "nudges": 0, "retries": 0, "answered_by_model": None, "backward_labels": 0}


def add_usage(u: dict, response, model: str) -> None:
    """Add one response's tokens and cost. With a server-side fallback, usage.iterations lists every attempt
    (each priced at its own model); otherwise the top-level usage is the whole call."""
    parts = list(getattr(response.usage, "iterations", None) or []) or [response.usage]
    for it in parts:
        m = getattr(it, "model", None) or (response.model if it is response.usage else model)
        p_in, p_out, p_read = _price(m)
        tok = {k: int(getattr(it, k, 0) or 0) for k in
               ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
        for k, v in tok.items():
            u[k] += v
        u["cost_usd"] += (tok["input_tokens"] * p_in + tok["cache_creation_input_tokens"] * p_in * CACHE_WRITE
                          + tok["cache_read_input_tokens"] * p_read + tok["output_tokens"] * p_out) / 1e6
    u["calls"] += 1
    u["answered_by_model"] = response.model


def _echo(content: list) -> list:
    """Assistant content to send back unchanged, except that after a mid-output fallback the thinking and
    tool_use blocks before the last `fallback` block are left out (claude-api skill, refusal fallbacks)."""
    cut = max((i for i, b in enumerate(content) if b.type == "fallback"), default=-1)
    return [b for i, b in enumerate(content)
            if i >= cut or b.type not in ("thinking", "redacted_thinking", "tool_use")]


def worst_call_usd(input_tokens: int, max_tokens: int, fallback: bool) -> float:
    """Most one call can cost: all input at the cache-write rate plus max_tokens of output, at the highest price
    of any model a fallback could use, once per attempt (a fallback re-bills input and output)."""
    p_in = max(v[0] for v in CLAUDE_PRICES.values())
    p_out = max(v[1] for v in CLAUDE_PRICES.values())
    attempts = FALLBACK_ATTEMPTS if fallback else 1
    return attempts * (input_tokens * p_in * CACHE_WRITE + max_tokens * p_out) / 1e6


def claude_call(client, req: dict, times: list[float], nudge: str, usage: dict, input_tokens: int = 0,
                room_usd: float = math.inf) -> tuple[tuple | None, str, str]:
    """One labeled request (episode or chunk): (stage names, notes) or None, a status and an error message. Tool choice
    is auto (forced tool choice is rejected on claude-opus-5-5): one nudge if there is no tool call, one retry with
    the problems sent back as an is_error tool_result. Before every call: usage cost so far + the call's worst case
    (input_tokens estimate + the output already echoed back) must stay within room_usd, else "failed_budget"."""
    messages = copy.copy(req["messages"])
    kw = {k: v for k, v in req.items() if k != "messages"}
    tool = next(t for t in req["tools"] if t["name"] == TOOL_NAME)
    stages = tool["input_schema"]["properties"]["labels"]["items"]["properties"]["stage"]["enum"]
    nudged = retried = False
    echoed = 0
    while True:
        worst = worst_call_usd(input_tokens + echoed, req["max_tokens"], "fallbacks" in req)
        if usage["cost_usd"] + worst > room_usd:
            left = room_usd - usage["cost_usd"]
            return None, "failed_budget", f"next call could cost ${worst:.2f}; only ${left:.2f} left under --max-usd"
        with client.beta.messages.stream(messages=messages, **kw) as stream:
            r = stream.get_final_message()
        add_usage(usage, r, req["model"])
        if r.stop_reason == "refusal":
            cat = getattr(getattr(r, "stop_details", None), "category", None)
            return None, "failed_refusal", f"refusal (category {cat})"
        if r.stop_reason == "max_tokens":
            return None, "failed_max_tokens", f"hit max_tokens={req['max_tokens']}"
        echo = _echo(r.content)          # after a mid-output fallback: only the final answer's blocks
        echoed += int(getattr(r.usage, "output_tokens", 0) or 0)
        block = next((b for b in reversed(echo) if b.type == "tool_use" and b.name == TOOL_NAME), None)
        if block is None:
            if nudged:
                return None, "failed_no_tool", f"no {TOOL_NAME} call after a nudge"
            nudged = True
            usage["nudges"] += 1
            messages += [{"role": "assistant", "content": echo}, {"role": "user", "content": nudge}]
            continue
        result, problems = check_labels(block.input, times, stages)
        if not problems:
            return result, "ok", ""
        if retried:
            return None, "failed_invalid", "; ".join(problems)
        retried = True
        usage["retries"] += 1
        messages += [{"role": "assistant", "content": echo},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                                                   "content": "The submission has these problems:\n- "
                                                              + "\n- ".join(problems)
                                                              + f"\nFix them and submit again with {TOOL_NAME}."}]}]


def chunk_indices(n: int, max_n: int | None = None) -> list[list[int]]:
    """Frame indices per request. Up to max_n frames: one request. More: k = ceil(n / max_n) interleaved chunks,
    chunk j = frames j, j+k, j+2k, ..., so every chunk spans the whole episode and every frame is in exactly one."""
    k = max(1, math.ceil(n / (max_n or CHUNK_FRAMES)))
    return [list(range(j, n, k)) for j in range(k)]


def merge_chunks(chunks: list[list[int]], parts: list[list]) -> list:
    """Per-chunk lists back into frame (time) order."""
    out = [None] * sum(len(c) for c in chunks)
    for idx, part in zip(chunks, parts):
        for i, x in zip(idx, part):
            out[i] = x
    return out


def decode_options(answers: list[str], stages: list[str]) -> np.ndarray:
    """Stage names -> ordered class per frame (index into `stages`: 0 = not started, last = done). Not started only
    at the start, done only at the end, stages never go back (decode.ordered_viterbi; not started and done are its
    'dummy before start / after end' states)."""
    from .decode import ordered_viterbi
    n = len(stages)
    idx = np.array([stages.index(o) for o in answers])
    p = np.full((len(idx), n), (1 - DECODE["chosen_prob"]) / (n - 1))
    p[np.arange(len(idx)), idx] = DECODE["chosen_prob"]
    probs = np.c_[p[:, 1:n - 1], p[:, 0] + p[:, n - 1]]
    dec = ordered_viterbi(probs, DECODE["switch_penalty"], DECODE["skip_penalty"]) + 1   # 1..n-2 stages, n-1 dummy
    stage = np.flatnonzero(dec < n - 1)
    if not len(stage):                  # no stage frame: all not started or all done, whichever Claude used more
        return np.full(len(idx), n - 1 if (idx == n - 1).sum() > (idx == 0).sum() else 0)
    dec[:stage[0]] = 0
    return dec


def option_times(times: list[float], cls: np.ndarray, n_stages: int = 5) -> dict:
    """start_s (first frame past not started), start time of each stage (None if skipped), done_s (first done)."""
    first = lambda m: float(times[int(np.flatnonzero(m)[0])]) if m.any() else None   # noqa: E731
    return {"start_s": first(cls > 0), "stage_starts_s": [first(cls == k) for k in range(1, n_stages + 1)],
            "done_s": first(cls == n_stages + 1)}


def segments_from_times(tm: dict, length: int, names: list[str]) -> list:
    """Segments format at 30 fps. The first stage starts at frame 0 (not-started frames belong to it, as in the earlier label
    files; start_s stays in _times only); frames from done_s on are outside every stage."""
    ks = [k for k, s in enumerate(tm["stage_starts_s"]) if s is not None]
    starts = [0] + [min(int(round(tm["stage_starts_s"][k] * FPS)), length) for k in ks[1:]]
    end = length if tm["done_s"] is None else min(int(round(tm["done_s"] * FPS)), length)
    return [[names[k] for k in ks], starts, starts[1:] + [end]]


def image_tokens(w: int, h: int) -> int:
    """Visual tokens of one image: ceil(w/28) * ceil(h/28), capped at the high-resolution tier's 4784."""
    return min(math.ceil(w / 28) * math.ceil(h / 28), 4784)


def estimate_usd(req: dict, sizes: list[tuple[int, int]]) -> dict:
    """Rough cost of one request before sending it (no API call): image tokens + ~3 characters per text token;
    output guessed as 4000 + 150 per frame (notes, labels, thinking)."""
    text = sum(len(b["text"]) for b in req["messages"][0]["content"] if b["type"] == "text")
    system = len(req["system"][0]["text"]) + len(json.dumps(req["tools"]))
    img = sum(image_tokens(w, h) for w, h in sizes)
    p_in, p_out, _ = _price(req["model"])
    out = 4000 + 150 * len(sizes)
    usd = ((img + text / 3) * p_in + system / 3 * p_in * CACHE_WRITE + out * p_out) / 1e6
    tokens = int(img + (text + system) / 3)
    return {"image_tokens": img, "input_tokens": tokens, "output_tokens_guess": out, "usd": round(usd, 4),
            "worst_first_call_usd": round(worst_call_usd(tokens, req["max_tokens"], "fallbacks" in req), 4)}


def claude_client():
    """Anthropic client; ANTHROPIC_API_KEY comes from the repo's .env (never printed or written anywhere)."""
    import anthropic
    from dotenv import find_dotenv, load_dotenv
    load_dotenv(find_dotenv(usecwd=True))
    return anthropic.Anthropic()


def _write_dry_run(d: Path, ep: int, reqs: list[dict], chunks: list[list[int]], times: list[float],
                   jpegs: list[bytes]) -> None:
    epd = d / f"ep{ep}"
    epd.mkdir(parents=True, exist_ok=True)
    files = []
    for i, (t, jpg) in enumerate(zip(times, jpegs)):
        files.append(f"{i:03d}_t{_fmt_t(t)}s.jpg")
        (epd / files[-1]).write_bytes(jpg)
    for c, (req, idx) in enumerate(zip(reqs, chunks)):
        r = copy.deepcopy(req)
        names = iter(files[i] for i in idx)
        for b in r["messages"][0]["content"]:
            if b["type"] == "image":
                b["source"] = {"file": next(names)}
        (epd / f"request_{c}.json").write_text(json.dumps(r, indent=1))
        (epd / f"system_{c}.txt").write_text(r["system"][0]["text"])


def _sdk_version() -> str:
    from importlib.metadata import PackageNotFoundError, version
    try:
        return f"anthropic {version('anthropic')}"
    except PackageNotFoundError:
        return "anthropic not installed"


RESUME_KEYS = ("model", "effort", "prompt_sha256", "step_s", "size", "camera", "fallbacks")


def label_claude(cfg: Config, prompt_path: str, episodes: list[int], out: str, step_s: float = 1.0,
                 size: int = 640, effort: str = "medium", model: str = CLAUDE_MODEL, max_usd: float = 5.0,
                 max_tokens: int = MAX_TOKENS, fallback: bool = True, dry_run: bool = False, overwrite: bool = False,
                 client=None, ds=None) -> dict:
    """Label episodes with the Claude API; writes <out>.json (segments + _meta/_status/_times/_usage/_errors) and
    <out>.frames.parquet after every episode.

    Cost cap: an episode is skipped when spent + its estimate would pass max_usd, and every single call is checked
    against its worst case (worst_call_usd) before it is sent. If <out> exists the run resumes: ok/repaired episodes
    are kept and skipped, and the spend recorded there counts toward max_usd (`overwrite` starts fresh)."""
    names = list(cfg.stages.names)
    check_public(cfg)
    p = load_claude_prompt(prompt_path, names)
    if size > MAX_SIDE:
        raise ValueError(f"--size {size}: requests with more than 20 images need images of at most {MAX_SIDE} px")
    if step_s != 1.0:
        print(f"[claude] warning: the prompt says 'one every second' but --step-s is {step_s}", flush=True)
    ds = ds if ds is not None else open_dataset(cfg)
    # prompt `cameras` (config short names; default [top]): the first is the picture, the rest are tiled under it
    cam_names = list(p.get("cameras") or ["top"])
    missing = [c for c in cam_names if c not in dict(cfg.dataset.cameras)]
    if missing:
        raise ValueError(f"prompt cameras {missing} are not in dataset.cameras {list(dict(cfg.dataset.cameras))}")
    cam_keys = [dict(cfg.dataset.cameras)[c] for c in cam_names]
    cam = cam_keys[0] if len(cam_keys) == 1 else " + ".join(cam_keys)
    o = Path(out)
    fp = o.with_suffix(".frames.parquet")
    dry_dir = Path("reports/vlm") / o.stem / "dryrun"
    try:
        import anthropic
        api_errors = (anthropic.APIError,)
        fatal = (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError,
                 anthropic.BadRequestError)
    except ImportError:
        api_errors = fatal = ()
    stages = list(p["stages"])
    meta = {"method": "Claude API: one request per episode, one stage name per frame, ordered decoding",
            "stages": stages,
            "model": model, "effort": effort, "sdk": _sdk_version(), "prompt_file": prompt_path,
            "prompt_sha256": hashlib.sha256(Path(prompt_path).read_bytes()).hexdigest(), "step_s": step_s,
            "size": size, "camera": cam,
            **({"camera_layout": f"{cam_keys[0]} on top, {', '.join(cam_keys[1:])} side by side underneath"}
               if len(cam_keys) > 1 else {}),
            "jpeg_quality": JPEG_QUALITY, "max_tokens": max_tokens,
            "fallbacks": "default" if fallback else None, "max_images_per_request": MAX_IMAGES,
            "chunk_frames": CHUNK_FRAMES, "chunking": "interleaved (chunk j = frames j, j+k, ...)", "decode": DECODE,
            "max_usd": max_usd,
            "created": time.strftime("%Y-%m-%d %H:%M"), "spent_usd": 0.0, "runs": []}
    data = {"_meta": meta, "_status": {}, "_times": {}, "_usage": {}, "_errors": {}}
    rows, estimates, spent = [], {}, 0.0
    if o.exists() and not overwrite and not dry_run:
        old = json.loads(o.read_text())
        diff = {k: (old["_meta"].get(k), meta[k]) for k in RESUME_KEYS if old["_meta"].get(k) != meta[k]}
        if diff:
            raise ValueError(f"{o} was made with different settings {diff}; use --overwrite or another --out")
        done = {k for k, st in old["_status"].items() if st in ("ok", "repaired")}
        meta.update(created=old["_meta"]["created"], runs=old["_meta"].get("runs", []))
        spent = float(old["_meta"].get("spent_usd", 0.0))
        data.update(_status=dict(old["_status"]), _usage=dict(old.get("_usage", {})),
                    _times={k: v for k, v in old.get("_times", {}).items() if k in done},
                    _errors={k: v for k, v in old.get("_errors", {}).items() if k not in done})
        data.update({k: old[k] for k in done if k in old})
        if fp.exists():
            prev = pd.read_parquet(fp)
            rows = prev[prev["episode_index"].isin([int(k) for k in done])].to_dict("records")
        print(f"[claude] resuming {o}: {len(done)} episodes kept, ${spent:.3f} already spent", flush=True)
    run = {"started": time.strftime("%Y-%m-%d %H:%M"), "spent_usd": 0.0}
    meta["runs"].append(run)
    spent_before = spent
    if not dry_run and client is None:
        client = claude_client()

    def write() -> None:
        meta["spent_usd"] = round(spent, 4)
        run["spent_usd"] = round(spent - spent_before, 4)
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(json.dumps(data, indent=1))
        pd.DataFrame(rows, columns=["episode_index", "t_s", "frame_index", "stage", "decoded", "note"]).to_parquet(fp)

    def stop_rest(i: int) -> None:
        for e in episodes[i:]:
            data["_status"].setdefault(str(e), "not_run_budget")

    for i, ep in enumerate(episodes):
        key = str(ep)
        if data["_status"].get(key) in ("ok", "repaired"):
            continue
        length = int(ds.episodes.loc[ep, "length"])
        frames = prompt_frames(ds, ep, cam_keys, step_s, size)
        times = [t for t, _ in frames]
        jpegs = [stamp_jpeg(im, t) for t, im in frames]
        chunks = chunk_indices(len(frames))
        every = len(chunks) * step_s if len(chunks) > 1 else None
        reqs = [claude_request(p, [times[j] for j in idx], [jpegs[j] for j in idx], length / FPS, model, effort,
                               max_tokens, fallback, every) for idx in chunks]
        ests = [estimate_usd(r, [frames[j][1].size for j in idx]) for r, idx in zip(reqs, chunks)]
        est = sum(e["usd"] for e in ests)
        estimates[key] = {"frames": len(frames), "chunks": len(chunks), "usd": round(est, 4),
                          **{k: sum(e[k] for e in ests) for k in
                             ("image_tokens", "input_tokens", "output_tokens_guess", "worst_first_call_usd")}}
        if dry_run:
            _write_dry_run(dry_dir, ep, reqs, chunks, times, jpegs)
            print(f"[claude] dry run {i + 1}/{len(episodes)} episode {ep}: {len(frames)} frames, estimate ${est:.3f}, "
                  f"worst case of the first call ${estimates[key]['worst_first_call_usd']:.2f}", flush=True)
            continue
        data["_status"].pop(key, None)
        if spent + est > max_usd:
            stop_rest(i)
            print(f"[claude] stop: spent ${spent:.3f} + estimate ${est:.3f} for episode {ep} > --max-usd {max_usd}")
            break
        usage, parts, status, err = new_usage(), [], "ok", ""
        try:
            for idx, req, e in zip(chunks, reqs, ests):
                res, status, err = claude_call(client, req, [times[j] for j in idx], p["nudge"], usage,
                                               e["input_tokens"], max_usd - spent)
                if res is None:
                    break
                parts.append(res)
        except api_errors as e:
            status, err = "failed_api_error", f"{type(e).__name__}: {e}"
            if isinstance(e, fatal):
                spent += usage["cost_usd"]
                data["_status"][key], data["_errors"][key], data["_usage"][key] = status, err, usage
                write()
                raise
        spent += usage["cost_usd"]
        usage["cost_usd"] = round(usage["cost_usd"], 5)
        if usage["calls"]:
            data["_usage"][key] = usage
        if status == "failed_budget":
            data["_status"][key] = "failed_budget" if usage["calls"] else "not_run_budget"
            data["_errors"][key] = err
            stop_rest(i + 1)
            write()
            print(f"[claude] stop before a call in episode {ep}: {err}", flush=True)
            break
        if status != "ok":
            data["_status"][key], data["_errors"][key] = status, err
            write()
            print(f"[claude] {i + 1}/{len(episodes)} episode {ep}: {status} ({err}); spent ${spent:.3f}", flush=True)
            continue
        answers = merge_chunks(chunks, [x[0] for x in parts])     # decoding below smooths chunk disagreements
        notes = merge_chunks(chunks, [x[1] for x in parts])
        raw = np.array([stages.index(x) for x in answers])
        usage["backward_labels"] = int((np.diff(raw) < 0).sum())
        cls = decode_options(answers, stages)
        tm = option_times(times, cls, len(names))
        if all(s is None for s in tm["stage_starts_s"]):
            data["_status"][key] = "failed_no_stages"
            data["_errors"][key] = f"no stage frame: every frame decoded as {stages[int(cls[0])]!r}"
            write()
            continue
        data["_errors"].pop(key, None)
        data["_status"][key] = "ok" if (cls == raw).all() else "repaired"
        data["_times"][key] = {**tm, "length": length}
        data[key] = segments_from_times(tm, length, names)
        rows += [{"episode_index": ep, "t_s": t, "frame_index": int(round(t * FPS)), "stage": st,
                  "decoded": stages[c], "note": nt} for t, st, c, nt in zip(times, answers, cls, notes)]
        write()
        print(f"[claude] {i + 1}/{len(episodes)} episode {ep}: {data['_status'][key]}, start {tm['start_s']}, "
              f"stages {tm['stage_starts_s']}, done {tm['done_s']}; ${usage['cost_usd']:.3f} "
              f"(spent ${spent:.3f}, by {usage['answered_by_model']})", flush=True)
    if dry_run:
        dry_dir.mkdir(parents=True, exist_ok=True)
        summary = {"episodes": estimates, "total_usd": round(sum(e["usd"] for e in estimates.values()), 4),
                   "note": "rough estimate, no API calls; output tokens are a guess. worst_first_call_usd is what the "
                           "per-call cost cap reserves before the first call of each chunk."}
        (dry_dir / "estimate.json").write_text(json.dumps(summary, indent=1))
        print(f"[claude] dry run -> {dry_dir} (estimate ${summary['total_usd']:.2f})")
        return summary
    write()
    print(f"[claude] -> {o} (spent ${spent - spent_before:.3f} this run, ${spent:.3f} in total)")
    return data


# --- scoring + review page -----------------------------------------------------------------------
def _stage_frames(starts: list[int | None], done: int | None, length: int) -> np.ndarray:
    """Per 30-fps frame: 1..n = stage, n + 1 = done. Frames before the first stage count as stage 1 (old labels
    have no 'not started' stage)."""
    lab = np.ones(length, dtype=int)
    for k, s in enumerate(starts):
        if s is not None:
            lab[min(s, length):] = k + 1
    if done is not None:
        lab[min(done, length):] = len(starts) + 1
    return lab


def reference_stages(ep: int, gold: dict, hand: dict, done_times: dict, names: list[str], length: int):
    """(source, stage start frames [5], done frame) from test_gold_v3 (seconds) or hand_train_end (frames). A missing
    end, or one past the episode (gold files use 9999 for "to the end"), becomes the episode length (no done)."""
    c = gold.get(str(ep))
    if c is not None:
        if c.get("unclear") or "stages_s" not in c:
            return None
        starts = [int(round(s * FPS)) for s, _ in c["stages_s"]] + [None] * (len(names) - len(c["stages_s"]))
        done = done_times.get(str(ep), c["stages_s"][-1][1] if len(c["stages_s"][-1]) > 1 else None)
        return "test_gold_v3", starts, length if done is None else min(int(round(done * FPS)), length)
    seg = hand.get(str(ep))
    if seg is None or ep in hand.get("_unclear", []):
        return None
    by = dict(zip(seg[0], seg[1]))
    starts = [by.get(nm) for nm in names]
    done = done_times.get(str(ep))
    return "hand_train_end", starts, min(int(round(done * FPS)) if done is not None else int(max(seg[2])), length)


def _change_stats(v: list[float], missing: int) -> dict:
    a = np.abs(v)
    return {"n": len(v), "missing": missing, "median_signed_s": float(np.median(v)) if v else None,
            "median_abs_s": float(np.median(a)) if v else None,
            "within_0.5s": float((a <= 0.5).mean()) if v else None, "within_1s": float((a <= 1).mean()) if v else None}


def score_claude(cfg: Config, labels_path: str, out: str, gold_path: str = "labels/test_gold_v3.json",
                 hand_path: str = "labels/hand_train_end.json", done_path: str = "labels/done_times.json",
                 review: bool = True, ds=None) -> dict:
    """Agreement of Claude API labels with the earlier Claude labels, every frame at 30 fps (not started counts as
    the first stage; frames from the done time on count as done). Within ±0.5 s / ±1 s: frames that close to a reference stage
    change are left out (evaluate._boundary_distance convention)."""
    names = list(cfg.stages.names)
    lab = json.loads(Path(labels_path).read_text())
    gold, hand = json.loads(Path(gold_path).read_text()), json.loads(Path(hand_path).read_text())
    done_times = json.loads(Path(done_path).read_text())["done_s"]
    change_names = names[1:] + ["done"]
    errs = {nm: [] for nm in change_names}
    missing = dict.fromkeys(change_names, 0)
    per_ep, refs, tot = {}, {}, np.zeros(3)
    n_frames = np.zeros(3)
    for key, tm in lab.get("_times", {}).items():
        ep = int(key)
        length = tm["length"]
        ref = reference_stages(ep, gold, hand, done_times, names, length)
        if ref is None:
            continue
        src, rstarts, rdone = ref
        ours = [None if s is None else int(round(s * FPS)) for s in tm["stage_starts_s"]]
        odone = None if tm["done_s"] is None else int(round(tm["done_s"] * FPS))
        a, b = _stage_frames(ours, odone, length), _stage_frames(rstarts, rdone, length)
        refs[ep] = b
        change = np.flatnonzero(b[1:] != b[:-1]) + 1
        f = np.arange(length)
        dist = np.abs(f[:, None] - change[None, :]).min(1) if len(change) else np.full(length, np.inf)
        ok = a == b
        masks = [np.ones(length, bool), dist > FPS / 2, dist > FPS]
        tot += [ok[m].sum() for m in masks]
        n_frames += [m.sum() for m in masks]
        e = {}
        for k, nm in enumerate(change_names, start=1):
            o_, r_ = (ours[k], rstarts[k]) if k < len(names) else (odone, rdone)
            if o_ is None or r_ is None:
                missing[nm] += 1
                e[nm] = None
            else:
                e[nm] = (o_ - r_) / FPS
                errs[nm].append(e[nm])
        per_ep[key] = {"reference": src, "accuracy_every_frame": float(ok.mean()),
                       "accuracy_excl_0.5s_of_change": float(ok[masks[1]].mean()),
                       "accuracy_excl_1s_of_change": float(ok[masks[2]].mean()),
                       "start_s": tm["start_s"], "change_error_s": e, "status": lab["_status"].get(key)}
    usage = lab.get("_usage", {})
    res = {"what": "Agreement with earlier Claude labels (labels/test_gold_v3.json for test episodes, "
                   "labels/hand_train_end.json for train/val), not human-checked ground truth. Not started is "
                   "counted as the first stage; start_s has no reference and is only reported.",
           "labels": labels_path, "model": lab["_meta"].get("model"), "episodes_scored": len(per_ep),
           "status": pd.Series(lab.get("_status", {}), dtype=object).value_counts().to_dict(),
           "cost_usd": round(sum(u.get("cost_usd", 0) for u in usage.values()), 4),
           "accuracy_every_frame": float(tot[0] / n_frames[0]) if n_frames[0] else None,
           "accuracy_excl_0.5s_of_change": float(tot[1] / n_frames[1]) if n_frames[1] else None,
           "accuracy_excl_1s_of_change": float(tot[2] / n_frames[2]) if n_frames[2] else None,
           "stage_changes": {nm: _change_stats(v, missing[nm]) for nm, v in errs.items()},
           "per_episode": per_ep}
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_episode"}, indent=1))
    if review:
        review_page(cfg, labels_path, lab, refs, res, o, ds=ds)
    return res


def review_page(cfg: Config, labels_path: str, lab: dict, refs: dict, res: dict, out: Path, size: int = 320,
                ds=None) -> Path:
    """Static page: per episode the 1-fps frames with time, Claude's stage and note, and the reference stage;
    disagreements (not started counted as the first stage) are outlined in red. Frames are JPEG files next to the
    page."""
    fp = Path(labels_path).with_suffix(".frames.parquet")
    rows = pd.read_parquet(fp) if fp.exists() else pd.DataFrame(columns=["episode_index"])
    ds = ds if ds is not None else open_dataset(cfg)
    cam = dict(cfg.dataset.cameras)["top"]
    step = float(lab["_meta"].get("step_s", 1.0))
    stages = lab["_meta"].get("stages") or ["Not started", *cfg.stages.names, "Done"]
    parts = [f"<h1>Claude stage labels: {html.escape(labels_path)}</h1>",
             f"<p>{html.escape(res['what'])} Red = Claude (not started read as the first stage) disagrees with the reference. Overall: every frame {res['accuracy_every_frame']}, "
             f"excluding ±1 s of a change {res['accuracy_excl_1s_of_change']}.</p>"]
    for key, tm in lab.get("_times", {}).items():
        ep = int(key)
        g = rows[rows["episode_index"] == ep]
        if not len(g):
            continue
        frames = dict(episode_frames(ds, ep, cam, step, size))
        d = out / "frames" / f"ep{ep}"
        d.mkdir(parents=True, exist_ok=True)
        info = res["per_episode"].get(key, {})
        ref = refs.get(ep)
        fmt = lambda v: "-" if v is None else _fmt_t(v)   # noqa: E731
        parts.append(f"<h2>Episode {ep} ({lab['_status'].get(key)})</h2><p>Claude: start {fmt(tm['start_s'])} s; "
                     + ", ".join(f"{html.escape(stages[k + 1])} {fmt(s)} s" for k, s in enumerate(tm["stage_starts_s"]))
                     + f"; {html.escape(stages[-1])} {fmt(tm['done_s'])} s.")
        if ref is not None:
            ch = [(int(i), html.escape(stages[ref[i]])) for i in np.flatnonzero(np.diff(ref) != 0) + 1]
            parts.append(" Reference (" + html.escape(str(info.get("reference"))) + "): "
                         + ", ".join(f"{x} {_fmt_t(i / FPS)} s" for i, x in ch)
                         + f". Agreement {info.get('accuracy_every_frame', 0):.3f} every frame, "
                           f"{info.get('accuracy_excl_1s_of_change', 0):.3f} excl. ±1 s.")
        parts.append("</p><div class='grid'>")
        for r in g.itertuples():
            name = f"t{int(round(r.t_s * 10)):05d}.jpg"
            if r.t_s in frames:
                frames[r.t_s].convert("RGB").save(d / name, quality=80)
            rl = stages[ref[min(int(r.frame_index), len(ref) - 1)]] if ref is not None else "?"
            ours = stages[1] if r.decoded == stages[0] else r.decoded
            bad = ref is not None and ours != rl
            said = html.escape(str(r.stage))
            shown = said if r.stage == r.decoded else f"{said} &rarr; {html.escape(str(r.decoded))}"
            parts.append(f"<figure class='{'bad' if bad else ''}'><img src='frames/ep{ep}/{name}' loading='lazy'>"
                         f"<figcaption><b>t={_fmt_t(r.t_s)}s</b> Claude <b>{shown}</b> ref <b>{html.escape(rl)}</b><br>"
                         f"{html.escape(str(r.note))}</figcaption></figure>")
        parts.append("</div>")
    page = out / "review.html"
    style = ("body{font-family:sans-serif;margin:16px}.grid{display:grid;grid-template-columns:repeat(auto-fill,"
             "minmax(240px,1fr));gap:8px}figure{margin:0;border:3px solid #ddd;padding:4px;font-size:12px}"
             "figure.bad{border-color:#d22}img{width:100%}")
    page.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Claude labels review</title>"
                    f"<style>{style}</style></head><body>{''.join(parts)}</body></html>")
    print(f"[claude] review page -> {page}")
    return page

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["label-claude", "score-claude"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--prompt")
    ap.add_argument("--episodes", default="test", help="test | val | train | all | comma list")
    ap.add_argument("--out", required=True)
    ap.add_argument("--step-s", "--stage-step-s", dest="step_s", type=float, default=1.0)
    ap.add_argument("--size", type=int, default=640, help="longest image side (640 = native)")
    ap.add_argument("--model", default=CLAUDE_MODEL)
    ap.add_argument("--effort", default="medium", help="low | medium | high | xhigh | max")
    ap.add_argument("--max-usd", type=float, default=5.0, help="stop before passing this spend")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="output cap per call (incl. thinking)")
    ap.add_argument("--overwrite", action="store_true", help="start fresh instead of resuming --out")
    ap.add_argument("--no-fallback", action="store_true", help="no server-side refusal fallback")
    ap.add_argument("--dry-run", action="store_true", help="write requests + frames, no API calls")
    ap.add_argument("--labels", help="score-claude: label file from label-claude")
    ap.add_argument("--no-review", action="store_true", help="score-claude: skip the review page")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    if args.step == "score-claude":
        score_claude(cfg, args.labels, args.out, review=not args.no_review)
        return
    if args.episodes in ("test", "val", "train"):
        eps = json.loads(Path(cfg.split.file).read_text())[args.episodes]
    elif args.episodes == "all":
        eps = [int(e) for e in pd.read_parquet(Path(cfg.cache_dir) / "index.parquet")["episode_index"]]
    else:
        eps = [int(x) for x in args.episodes.split(",")]
    label_claude(cfg, args.prompt, eps, args.out, args.step_s, args.size, args.effort, args.model, args.max_usd,
                 args.max_tokens, not args.no_fallback, args.dry_run, args.overwrite)


if __name__ == "__main__":
    main()
