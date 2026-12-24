"""Download only the files a run needs, choose its episodes, and split them by episode.

One dataset (`dataset.repo_id` + `dataset.root`), or several recording sessions read as one (`dataset.sessions`, a
list of {name, repo_id, root, id_offset[, revision]}; v3.MultiV3Dataset): session episode e is global episode
id_offset + e everywhere downstream. `dataset.session_roots: {name: path}` overrides a session's root (e.g. where the
GPU box keeps it: --set dataset.session_roots.fri-tom-mat=data/ethrc_box/fri).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from huggingface_hub import snapshot_download

from .config import Config
from .v3 import MultiV3Dataset, V3Dataset, parse_episode_spec


def open_local(cfg: Config):
    """Local v2.1 sources (`dataset.format: v2.1`, `dataset.sources`); never downloaded."""
    from .v21 import V21Dataset
    return V21Dataset(list(cfg.dataset.sources), int(cfg.dataset.get("fps", 30)))


def sessions(cfg: Config) -> list[dict]:
    """The config's sessions with their roots resolved (dataset.session_roots overrides); [] for one dataset."""
    over = dict(cfg.dataset.get("session_roots") or {})
    out = []
    for i, s in enumerate(cfg.dataset.get("sessions") or []):
        s = dict(s)
        name = str(s.get("name", i))
        for key in ("repo_id", "root"):
            if key not in s and not (key == "root" and name in over):
                raise ValueError(f"dataset.sessions[{i}] ({name}) needs {key}")
        s.update(name=name, root=str(over.get(name, s.get("root"))), id_offset=int(s.get("id_offset", 0)))
        out.append(s)
    unknown = set(over) - {s["name"] for s in out}
    if unknown:
        raise ValueError(f"dataset.session_roots names no session: {sorted(unknown)}")
    return out


def open_dataset(cfg: Config):
    """The dataset a config reads, without downloading: local v2.1, several sessions, or one v3.0 root."""
    if cfg.dataset.get("format") == "v2.1":
        return open_local(cfg)
    if cfg.dataset.get("sessions"):
        return MultiV3Dataset(sessions(cfg))
    return V3Dataset(cfg.dataset.root)


def _revision(cfg: Config, s: dict) -> str:
    return s.get("revision") or cfg.dataset.get("revision") or "main"


def fetch_metadata(cfg: Config) -> V3Dataset:
    if cfg.dataset.get("format") == "v2.1":
        return open_local(cfg)
    if cfg.dataset.get("sessions"):
        for s in sessions(cfg):
            snapshot_download(s["repo_id"], repo_type="dataset", revision=_revision(cfg, s),
                              local_dir=s["root"], allow_patterns=["meta/*"])
        return open_dataset(cfg)
    snapshot_download(cfg.dataset.repo_id, repo_type="dataset", revision=cfg.dataset.revision,
                      local_dir=cfg.dataset.root, allow_patterns=["meta/*"])
    return V3Dataset(cfg.dataset.root)


def select_episodes(cfg: Config, ds: V3Dataset) -> list[int]:
    spec = cfg.dataset.episodes
    if spec == "all":
        episodes = [int(e) for e in ds.episodes.index]
    elif spec == "annotated":
        episodes = ds.annotated_episodes(cfg.dataset.stage_prefix)
        if not episodes:
            raise ValueError(f"no episodes have {cfg.dataset.stage_prefix}_* stage labels")
    else:
        episodes = parse_episode_spec(spec, list(ds.episodes.index))
    min_s = cfg.dataset.get("min_length_s")
    if min_s:                       # drop aborted recordings (e.g. 3-s box episodes); unset = keep all
        episodes = [e for e in episodes if int(ds.episodes.loc[e, "length"]) >= float(min_s) * ds.fps]
    if cfg.dataset.max_episodes:
        episodes = episodes[: cfg.dataset.max_episodes]
    return sorted(episodes)


def fetch(cfg: Config) -> tuple[V3Dataset, list[int]]:
    """Download metadata, then the data parquets and camera videos holding the selected episodes."""
    ds = fetch_metadata(cfg)
    episodes = select_episodes(cfg, ds)
    if cfg.dataset.get("format") == "v2.1":
        print(f"[fetch] local v2.1 dataset, {len(episodes)} episodes, nothing to download")
        return ds, episodes
    cameras = dict(cfg.dataset.cameras)
    if isinstance(ds, MultiV3Dataset):
        for k, s in enumerate(ds.sessions):
            mine = [e for e in episodes if ds.locate(e)[0] == k]
            if not mine:
                continue
            part, root = ds.parts[k], Path(s["root"])
            local = [ds.locate(e)[1] for e in mine]
            patterns = [str(part.data_path(c, f).relative_to(root)) for c, f in part.data_files(local)]
            patterns += [str(part.video_path(key, c, f).relative_to(root))
                         for key, c, f in part.video_files(local, cameras)]
            print(f"[fetch] session {s['name']}: {len(mine)} episodes -> {len(patterns)} files")
            snapshot_download(s["repo_id"], repo_type="dataset", revision=_revision(cfg, s),
                              local_dir=s["root"], allow_patterns=patterns, max_workers=8)
        return open_dataset(cfg), episodes
    patterns = [str(ds.data_path(c, f).relative_to(ds.root)) for c, f in ds.data_files(episodes)]
    patterns += [str(ds.video_path(k, c, f).relative_to(ds.root)) for k, c, f in ds.video_files(episodes, cameras)]
    print(f"[fetch] {len(episodes)} episodes -> {len(patterns)} files")
    snapshot_download(cfg.dataset.repo_id, repo_type="dataset", revision=cfg.dataset.revision,
                      local_dir=cfg.dataset.root, allow_patterns=patterns, max_workers=8)
    return V3Dataset(cfg.dataset.root), episodes


def make_split(cfg: Config, episodes: list[int]) -> dict[str, list[int]]:
    """Split by whole episodes with a fixed seed. Reuses the saved split if it matches."""
    path = Path(cfg.split.file)
    if path.exists():
        saved = json.loads(path.read_text())
        if sorted(saved["episodes"]) == sorted(episodes):
            return {k: saved[k] for k in ("train", "val", "test")}
        raise ValueError(f"{path} was made for a different episode set; delete it or set split.file")

    fr = cfg.split.fractions
    shuffled = list(episodes)
    random.Random(cfg.split.seed).shuffle(shuffled)
    n_val = max(1, round(len(shuffled) * fr["val"]))
    n_test = max(1, round(len(shuffled) * fr["test"]))
    split = {
        "test": sorted(shuffled[:n_test]),
        "val": sorted(shuffled[n_test:n_test + n_val]),
        "train": sorted(shuffled[n_test + n_val:]),
    }
    if not split["train"]:
        raise ValueError("split left no training episodes")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": cfg.split.seed, "fractions": dict(fr), "episodes": sorted(episodes),
                                **split}, indent=1))
    return split
