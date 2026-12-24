"""Which box episodes Claude labels, and the box split that goes with it (configs/box_v1.yaml).

    .venv/bin/python scripts/box_episode_list.py [--config configs/box_v1.yaml] [--seed 42] [--force]

Writes
  labels/box_claude_episodes.json  pilot (2 per session: 1 seed + 1 test), seed and test episodes for
                                   `vlm_label label-claude` (global ids = id_offset + episode_index), and the rest (the
                                   stage labeler labels those), plus the too-short recordings left out.
  splits/box_v1.json               (config split.file) test = the Claude test episodes; val = ~20% of the Claude seed
                                   episodes (every session) + ~10% of the rest; train = the others. claude_to_recipe.py
                                   turns train/val Claude labels into seed labels and test ones into the test reference,
                                   so the split has to match the roles.

Quotas: --n-test (40) and --n-seed (50) episodes, split over the sessions proportional to their size (largest
remainder) with at least --min-per-session (2) of each role per session. Within a session the order is a fixed
seeded permutation: the first test-quota episodes are test, the next seed-quota ones seed; the first of each is the
pilot. Episode lengths come from each session's meta/episodes (config root, else the laptop cache
data/hf_cache/<repo with / -> __>); shorter than dataset.min_length_s = left out everywhere (select_episodes does the
same, so the split's episode list matches the pipeline's).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sarm_pipeline.config import load_config  # noqa: E402
from sarm_pipeline.data import sessions as config_sessions  # noqa: E402

FPS = 30


def episode_lengths(s: dict) -> pd.Series:
    """{episode_index: length in frames} from a session's meta/episodes (config root, else data/hf_cache)."""
    for root in (Path(s["root"]), ROOT / "data" / "hf_cache" / s["repo_id"].replace("/", "__")):
        files = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
        if files:
            e = pd.concat(pd.read_parquet(f, columns=["episode_index", "length"]) for f in files)
            return e.set_index("episode_index")["length"].astype(int).sort_index()
    raise FileNotFoundError(f"no meta/episodes for session {s['name']} (root {s['root']} or data/hf_cache)")


def quotas(sizes: dict[str, int], total: int, minimum: int) -> dict[str, int]:
    """Proportional to size (largest remainder), at least `minimum` each, never more than a session has."""
    q = {k: min(minimum, n) for k, n in sizes.items()}
    left = total - sum(q.values())
    if left < 0:
        raise ValueError(f"{total} is less than {minimum} per session")
    room = {k: sizes[k] - q[k] for k in sizes}
    share = {k: left * room[k] / max(sum(room.values()), 1) for k in sizes}
    for k in sizes:
        q[k] += min(int(math.floor(share[k])), room[k])
    for k in sorted(sizes, key=lambda k: share[k] - math.floor(share[k]), reverse=True):
        if sum(q.values()) >= total:
            break
        if q[k] < sizes[k]:
            q[k] += 1
    return q


def build(sess: list[dict], lengths: dict[str, pd.Series], min_len_s: float | None, n_test: int, n_seed: int,
          min_per: int, seed: int, val_seed_frac: float = 0.2, val_rest_frac: float = 0.1) -> tuple[dict, dict]:
    eligible, short = {}, []
    for s in sess:
        ln = lengths[s["name"]]
        keep = ln[ln >= (min_len_s or 0) * FPS]
        eligible[s["name"]] = [s["id_offset"] + int(e) for e in keep.index]
        short += [s["id_offset"] + int(e) for e in ln.index if e not in keep.index]
    sizes = {k: len(v) for k, v in eligible.items()}
    q_test = quotas(sizes, n_test, min_per)
    q_seed = quotas({k: sizes[k] - q_test[k] for k in sizes}, n_seed, min_per)
    rng = np.random.default_rng(seed)
    roles = {"pilot": [], "seed": [], "test": [], "stage_labeler": []}
    val, per = [], {}
    for s in sess:
        name = s["name"]
        order = [int(x) for x in rng.permutation(eligible[name])]
        test, sd = order[:q_test[name]], order[q_test[name]:q_test[name] + q_seed[name]]
        rest = order[q_test[name] + q_seed[name]:]
        roles["test"] += test
        roles["seed"] += sd
        roles["stage_labeler"] += rest
        roles["pilot"] += sd[:1] + test[:1]
        n_vs = max(1, round(val_seed_frac * len(sd))) if len(sd) > 1 else 0   # >= 1 seed left for training
        n_vr = round(val_rest_frac * len(rest))
        val += sd[-n_vs:] if n_vs else []
        val += rest[-n_vr:] if n_vr else []
        per[name] = {"id_offset": s["id_offset"], "repo_id": s["repo_id"], "eligible": sizes[name],
                     "test": len(test), "seed": len(sd), "stage_labeler": len(rest)}
    roles = {k: sorted(v) for k, v in roles.items()}
    everything = sorted(x for v in eligible.values() for x in v)
    test_set, val_set = set(roles["test"]), set(val)
    split = {"seed": seed, "fractions": {"test": "Claude test episodes", "val": f"{val_seed_frac:g} of seed + "
                                         f"{val_rest_frac:g} of the rest per session"},
             "episodes": everything, "train": sorted(e for e in everything if e not in test_set | val_set),
             "val": sorted(val_set), "test": sorted(test_set),
             "_made_by": "scripts/box_episode_list.py (test = labels/box_claude_episodes.json test)"}
    out = {"_notes": "Box episodes for Claude labeling (configs/box_v1.yaml, prompts/box_claude.yaml); global ids = "
                     "session id_offset + episode_index. pilot = 1 seed + 1 test per session (run first); seed = "
                     "Claude labels for the stage labeler (train/val split); test = Claude test reference (test "
                     "split, never trained on); stage_labeler = the rest, labeled by the stage labeler; "
                     f"excluded_short = recordings shorter than {min_len_s} s (dataset.min_length_s).",
           "_made_by": f"scripts/box_episode_list.py --seed {seed} --n-test {n_test} --n-seed {n_seed} "
                       f"--min-per-session {min_per}",
           "sessions": per, **roles, "excluded_short": sorted(short),
           "claude_episodes": sorted(roles["seed"] + roles["test"])}
    return out, split


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/box_v1.yaml")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-test", type=int, default=40)
    ap.add_argument("--n-seed", type=int, default=50)
    ap.add_argument("--min-per-session", type=int, default=2)
    ap.add_argument("--out", default="labels/box_claude_episodes.json")
    ap.add_argument("--force", action="store_true", help="overwrite the episode list and the split file")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    sess = config_sessions(cfg)
    lengths = {s["name"]: episode_lengths(s) for s in sess}
    out, split = build(sess, lengths, cfg.dataset.get("min_length_s"), args.n_test, args.n_seed,
                       args.min_per_session, args.seed)
    paths = [Path(args.out), Path(cfg.split.file)]
    clash = [p for p in paths if p.exists() and not args.force]
    if clash:
        sys.exit(f"refusing to overwrite {', '.join(map(str, clash))} (--force)")
    for p, obj in zip(paths, (out, split)):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=1) + "\n")
    print(json.dumps(out["sessions"], indent=1))
    print(f"pilot {out['pilot']}\nseed {len(out['seed'])}, test {len(out['test'])}, stage labeler "
          f"{len(out['stage_labeler'])}, excluded short {out['excluded_short']}")
    print(f"split {cfg.split.file}: train {len(split['train'])}, val {len(split['val'])} "
          f"({len(set(split['val']) & set(out['seed']))} seed), test {len(split['test'])}")


if __name__ == "__main__":
    main()
