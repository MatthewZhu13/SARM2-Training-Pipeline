"""Whole-episode stage labeler (offline), an addition to SARM2's stage estimator.

SARM2's stage estimator is causal: it sees the last 5 s and nothing else, which suits online
reward but not offline labeling, where the whole episode is available. This model reads the
cached SigLIP embeddings of every camera, the joint state and the elapsed time for the whole
episode (subsampled), runs a bidirectional GRU over it and predicts the stage of every step.
Predictions are then decoded in order (decode.py) and spread back to every frame.

Frames outside every labeled stage train the dummy class: after done, and before the first stage when the seed
labels have a Not-started period (scripts/claude_to_recipe.py --not-started). The ordered decoder tells the two apart
by position (decode.py), and predictions_to_segments drops dummy runs, so output segments start at the decoded first
touch.

Hold head: when the seed labels file has `_hold` (scripts/claude_to_recipe.py --hold: frames inside a fold stage where
the robot is clearly not folding), the model gets a second per-step output, hold vs active, trained with BCE on the
episodes listed there (loss weight `episode_stage.hold_weight`; `episode_stage.hold_pos_weight` > 1 weights the hold class up, default 1 =
unweighted). Predictions then carry a `p_hold` column
(ensemble_predict averages it) and pseudo.py writes `_hold` for every episode. Without `_hold` there is no hold head:
model, training and outputs are the original ones.

Hyperparameters and the checkpoint are chosen on the val split; test is scored once at the end.
Outputs in <run>/episode_stage/: best.pt, metrics.jsonl, metrics_<split>.json, predictions_<split>.parquet.

Optional `episode_stage` settings (all off by default; the default run is unchanged; scripts/sweep_labeler.sh
screens them):
  class_weights: [w_0, ..., w_S]      cross-entropy weight per class (last = dummy: done, and Not started when the
                                      seed labels start after frame 0)
  boundary_weight, boundary_radius_s  steps within boundary_radius_s (default 1 s) of a labeled stage change get
                                      loss weight 1 + boundary_weight
  boundary_into: [k, ...]             ... only changes into these classes (e.g. [3, 4, 5]: third, final fold, done)
  cameras: [left, right]              camera subset (default every cached camera)
  use_state: false                    leave out the joint state
  state_velocity_s: 0.5               append state[t] - state[t - 0.5 s] (normalized state units)
  time_features: false                leave out frame/length and seconds/60
  extra_train_labels, extra_train_weight
                                      self-training: a segments file labeling more *train* episodes (seed labels
                                      win; val/test never), with this loss weight (default 1)
  decode_stage_bias, decode_enter_penalty
                                      per-stage decoding bias / entry cost (decode.ordered_viterbi), S + 1 values
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .config import Config
from .decode import ordered_viterbi
from .evaluate import _boundary_distance, _stage_metrics
from .labels import episode_labels
from .train import run_dir, setup


class EpisodeStageModel(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int, layers: int, dropout: float, hold: bool = False):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(dropout), nn.Linear(in_dim, hidden), nn.GELU())
        self.rnn = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))
        # hold vs active logit per step; made last so the other layers' initialization is unchanged
        self.hold = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 1)) if hold else None

    def encode(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        packed = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.rnn(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        return h

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.out(self.encode(x, lengths))

    def forward_hold(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(stage logits (B, T, n), hold logits (B, T)); needs the hold head."""
        h = self.encode(x, lengths)
        return self.out(h), self.hold(h).squeeze(-1)


class _Episodes:
    """Per-episode feature sequences: [camera embeddings | state | state change | frame/length | seconds/60].

    Defaults: every camera, the state, no state change, both time features (the original inputs)."""

    def __init__(self, cache, fps: int, cameras: list[str] | None = None, use_state: bool = True,
                 velocity_s: float = 0.0, time_features: bool = True):
        self.c, self.fps = cache, fps
        cams = list(cameras) if cameras else list(cache.cameras)
        unknown = sorted(set(cams) - set(cache.cameras))
        if unknown:
            raise ValueError(f"episode_stage.cameras {unknown} not in the cache ({cache.cameras})")
        self.feat = np.concatenate([cache.emb[cam] for cam in cams]
                                   + ([cache.state.astype(np.float16)] if use_state else []), 1)
        self.vel = int(round(float(velocity_s) * fps))
        self.n_time = 2 if time_features else 0

    @property
    def dim(self) -> int:
        return self.feat.shape[1] + (self.c.state.shape[1] if self.vel else 0) + self.n_time

    def steps(self, ep: int, sub: float, offset: float = 0.0) -> np.ndarray:
        return np.arange(offset, self.c.length[ep], sub).astype(np.int64)

    def sequence(self, ep: int, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = self.c.row_start[ep] + frames
        parts = [self.feat[rows].astype(np.float32)]
        if self.vel:
            prev = self.c.row_start[ep] + np.maximum(frames - self.vel, 0)
            parts.append((self.c.state[rows] - self.c.state[prev]).astype(np.float32))
        if self.n_time:
            t = np.stack([frames / max(self.c.length[ep] - 1, 1), frames / self.fps / 60.0], 1)
            parts.append(t.astype(np.float32))
        return np.concatenate(parts, 1), self.c.stage[rows]

    def hold_target(self, ep: int, frames: np.ndarray) -> np.ndarray:
        """Per-step hold label (1 hold, 0 active, -1 not labeled); all -1 without hold labels in the cache."""
        if self.c.hold is None:
            return np.full(len(frames), -1, dtype=np.int8)
        return self.c.hold[self.c.row_start[ep] + frames]

    def boundary_weights(self, ep: int, frames: np.ndarray, weight: float, radius_s: float, into=None) -> np.ndarray:
        """1 + weight for steps within radius_s of a change of the episode's labeled stage (optionally only
        changes into the classes in `into`), else 1."""
        lab = self.c.stage[self.c.row_start[ep]:self.c.row_start[ep] + self.c.length[ep]]
        change = np.flatnonzero(np.diff(lab)) + 1
        if into is not None:
            change = change[np.isin(lab[change], list(into))]
        w = np.ones(len(frames), dtype=np.float32)
        if weight and len(change):
            w[np.abs(np.asarray(frames)[:, None] - change[None, :]).min(1) <= radius_s * self.fps] += weight
        return w


def _episode_data(cache, cfg: Config) -> _Episodes:
    e = cfg.episode_stage
    return _Episodes(cache, int(cfg.get("fps", 30)), e.get("cameras"), bool(e.get("use_state", True)),
                     float(e.get("state_velocity_s") or 0.0), bool(e.get("time_features", True)))


def _decode_kw(cfg: Config) -> dict:
    """ordered_viterbi settings: eval.decode penalties, plus the labeler's optional stage bias / entry penalty."""
    d, e = cfg.eval.get("decode", {}), cfg.episode_stage
    kw = {"switch_penalty": float(d.get("switch_penalty", 5.0)), "skip_penalty": float(d.get("skip_penalty", 5.0))}
    for key, arg in (("decode_stage_bias", "stage_bias"), ("decode_enter_penalty", "enter_penalty")):
        if e.get(key) is not None:
            kw[arg] = [float(v) for v in e.get(key)]
    return kw


def stage_loss(logits: torch.Tensor, y: torch.Tensor, label_smoothing: float, class_weights: torch.Tensor | None = None,
               frame_weights: torch.Tensor | None = None) -> torch.Tensor:
    """Cross-entropy over padded steps (y = -100 ignored). Without weights it is the original call. With them:
    sum(w_frame * w_class[y] * ce) / sum(w_frame * w_class[y]), which equals PyTorch's weighted mean when every
    frame weight is 1."""
    lg, t = logits.flatten(0, 1), y.flatten()
    if class_weights is None and frame_weights is None:
        return F.cross_entropy(lg, t, ignore_index=-100, label_smoothing=label_smoothing)
    per = F.cross_entropy(lg, t, weight=class_weights, ignore_index=-100, label_smoothing=label_smoothing,
                          reduction="none")
    valid = t != -100
    fw = frame_weights.flatten() if frame_weights is not None else torch.ones_like(per)
    cw = class_weights[t.clamp(min=0)] if class_weights is not None else torch.ones_like(per)
    return (per * fw)[valid].sum() / (cw * fw)[valid].sum().clamp(min=1e-8)


def hold_loss(hold_logits: torch.Tensor, targets: list[np.ndarray], pos_weight: float = 1.0) -> torch.Tensor:
    """BCE over the steps with a hold label (target 0/1; -1 and padding ignored); 0 when no step has one.
    pos_weight (episode_stage.hold_pos_weight) multiplies the loss of hold (positive) steps: > 1 makes the head
    call holds more readily. 1.0 = the original, unweighted call."""
    t = torch.full(hold_logits.shape, -1.0)
    for i, ti in enumerate(targets):
        t[i, :len(ti)] = torch.from_numpy(ti.astype(np.float32))
    t = t.to(hold_logits.device)
    valid = t >= 0
    if not valid.any():
        return hold_logits.sum() * 0.0
    if float(pos_weight) == 1.0:
        return F.binary_cross_entropy_with_logits(hold_logits[valid], t[valid])
    return F.binary_cross_entropy_with_logits(hold_logits[valid], t[valid],
                                              pos_weight=torch.tensor(float(pos_weight), device=hold_logits.device))


def _batch(seqs: list[tuple[np.ndarray, np.ndarray]], device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([len(x) for x, _ in seqs])
    x = torch.zeros(len(seqs), int(lengths.max()), seqs[0][0].shape[1])
    y = torch.full((len(seqs), int(lengths.max())), -100, dtype=torch.long)
    for i, (xi, yi) in enumerate(seqs):
        x[i, :len(xi)] = torch.from_numpy(xi)
        y[i, :len(yi)] = torch.from_numpy(yi.astype(np.int64))
    return x.to(device), y.to(device), lengths


@torch.no_grad()
def predict_episodes(model, data: _Episodes, episodes: list[int], sub: int, decode: dict, device) -> pd.DataFrame:
    """Stage for every frame of each episode: per-step probabilities, ordered decoding, held across the step.
    decode: eval.decode-style dict (switch/skip penalty), optionally with stage_bias / enter_penalty."""
    model.eval()
    kw = {"switch_penalty": float(decode.get("switch_penalty", 5.0)), "skip_penalty": float(decode.get("skip_penalty", 5.0))}
    kw.update({k: decode[k] for k in ("stage_bias", "enter_penalty") if decode.get(k) is not None})
    frames_out = []
    for ep in episodes:
        steps = data.steps(ep, sub)
        x, y, lengths = _batch([data.sequence(ep, steps)], device)
        p_hold = None
        if getattr(model, "hold", None) is not None:
            logits, hl = model.forward_hold(x, lengths)
            p_hold = torch.sigmoid(hl[0]).cpu().numpy()
        else:
            logits = model(x, lengths)
        probs = torch.softmax(logits[0], -1).cpu().numpy()
        decoded = ordered_viterbi(probs, **kw)
        frame = np.arange(data.c.length[ep])
        at = np.minimum(frame // sub, len(steps) - 1)
        d = pd.DataFrame({
            "episode_index": ep, "frame_index": frame,
            "stage_label": data.c.stage[data.c.row_start[ep] + frame],
            "stage_pred": probs.argmax(-1)[at], "stage_decoded": decoded[at]})
        if p_hold is not None:
            d["p_hold"] = p_hold[at]
        frames_out.append(d)
    return pd.concat(frames_out, ignore_index=True)


def score(preds: pd.DataFrame, n: int, fps: int) -> dict:
    near = _boundary_distance(preds) <= fps
    lab = preds["stage_label"].to_numpy()
    return {name: _stage_metrics(preds[col].to_numpy(), lab, n, near)
            for name, col in (("per_step", "stage_pred"), ("decoded", "stage_decoded"))}


def _excluded(cfg: Config, split: dict) -> set[int]:
    """Train/val episodes left out: those in `exclude_file`, and with `only_override_episodes`, every
    episode not relabeled in `labels.segments_override` (train on hand labels only)."""
    path = cfg.episode_stage.get("exclude_file")
    drop = set(json.loads(open(path).read())) if path else set()
    if cfg.episode_stage.get("only_override_episodes"):
        keep = {int(k) for k in json.loads(open(cfg.labels.segments_override).read()) if not k.startswith("_")}
        drop |= set(split["train"] + split["val"]) - keep
    return drop


def _fit(cfg: Config, data: _Episodes, n: int, train_eps: list[int], val_eps: list[int] | None, out, device,
         tag: str = "", ep_weight: dict[int, float] | None = None) -> EpisodeStageModel:
    """Train on train_eps. With val_eps, keep the epoch with the best decoded val accuracy; otherwise the last.
    ep_weight: loss weight per episode (default 1)."""
    e = cfg.episode_stage
    cw = e.get("class_weights")
    if cw is not None:
        if len(cw) != n:
            raise ValueError(f"episode_stage.class_weights needs {n} values (stages, then dummy), got {cw}")
        cw = torch.tensor([float(v) for v in cw], dtype=torch.float32, device=device)
    bw, radius = float(e.get("boundary_weight") or 0.0), float(e.get("boundary_radius_s", 1.0))
    into = e.get("boundary_into")
    ep_weight = {k: v for k, v in (ep_weight or {}).items() if v != 1.0}
    per_frame = bw > 0 or bool(ep_weight)
    use_hold = data.c.hold is not None          # the seed file has `_hold`: add the hold head
    hold_w = float(e.get("hold_weight", 0.5))
    hold_pw = float(e.get("hold_pos_weight", 1.0))
    fps, sub = int(cfg.get("fps", 30)), int(e.subsample)
    torch.manual_seed(int(cfg.get("seed", 42)))
    rng = np.random.default_rng(int(cfg.get("seed", 42)))
    model = EpisodeStageModel(data.dim, n, int(e.hidden), int(e.layers), float(e.dropout), hold=use_hold).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=float(e.lr), weight_decay=float(e.weight_decay))
    epochs, bs = int(e.epochs), int(e.batch_episodes)
    sched = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=float(e.lr), pct_start=0.1,
                                                total_steps=epochs * int(np.ceil(len(train_eps) / bs)))
    print(f"[episode-stage{tag}] {len(train_eps)} train / {len(val_eps or [])} val episodes, step every {sub} frames, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, device {device}"
          + (f", hold head (loss weight {hold_w}" + (f", pos_weight {hold_pw}" if hold_pw != 1.0 else "") + ")"
             if use_hold else ""), flush=True)

    best, log, t0 = -1.0, open(out / f"metrics{tag}.jsonl", "w"), time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(train_eps)
        for i in range(0, len(order), bs):
            seqs, ws, hts = [], [], []
            for ep in order[i:i + bs]:
                # speed and phase augmentation: random step size around `sub` and random offset
                s = sub * rng.uniform(0.75, 1.33)
                steps = data.steps(int(ep), s, rng.uniform(0, s))
                x, y = data.sequence(int(ep), steps)
                k = x.shape[1] - data.n_time                       # noise on every input but the time features
                x[:, :k] += rng.normal(0, float(e.noise), (len(x), k)).astype(np.float32)
                seqs.append((x, y))
                if per_frame:
                    ws.append(data.boundary_weights(int(ep), steps, bw, radius, into) * ep_weight.get(int(ep), 1.0))
                if use_hold:
                    hts.append(data.hold_target(int(ep), steps))
            x, y, lengths = _batch(seqs, device)
            fw = None
            if per_frame:
                fw = torch.zeros(y.shape, dtype=torch.float32)
                for j, w in enumerate(ws):
                    fw[j, :len(w)] = torch.from_numpy(w)
                fw = fw.to(device)
            if use_hold:
                logits, hl = model.forward_hold(x, lengths)
                loss = stage_loss(logits, y, float(e.label_smoothing), cw, fw) + hold_w * hold_loss(hl, hts, hold_pw)
            else:
                loss = stage_loss(model(x, lengths), y, float(e.label_smoothing), cw, fw)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
        rec = {"epoch": epoch, "loss": loss.item(), "minutes": (time.time() - t0) / 60}
        if val_eps:
            val = score(predict_episodes(model, data, val_eps, sub, _decode_kw(cfg), device), n, fps)
            rec.update(val_acc=val["per_step"]["accuracy"], val_acc_decoded=val["decoded"]["accuracy"])
            if rec["val_acc_decoded"] > best:
                best = rec["val_acc_decoded"]
                torch.save({"model": model.state_dict(), "epoch": epoch, "config": cfg.to_dict()}, out / f"best{tag}.pt")
                rec["best"] = True
        log.write(json.dumps(rec) + "\n"); log.flush()
        if epoch % 5 == 0 or rec.get("best"):
            extra = f", val_acc {rec['val_acc']:.4f}, decoded {rec['val_acc_decoded']:.4f}" if val_eps else ""
            print(f"[episode-stage{tag}] epoch {epoch}: loss {loss.item():.4f}{extra}{' (best)' if rec.get('best') else ''}",
                  flush=True)
    if val_eps:
        model.load_state_dict(torch.load(out / f"best{tag}.pt", map_location=device)["model"])
    else:
        torch.save({"model": model.state_dict(), "epoch": epochs, "config": cfg.to_dict()}, out / f"last{tag}.pt")
    return model


def _apply_pseudo_labels(cfg: Config, cache, split: dict) -> None:
    """Replace the stage labels of train/val episodes with out-of-fold decoded predictions (self-training).

    Episodes are chosen by agreement below `pseudo_labels.max_agreement`, measured on
    `pseudo_labels.select_file` (default: `file`) against the labels that run saw; for later rounds,
    point `select_file` at the round-1 run so selection stays relative to the dataset labels.
    Test episodes are never touched.
    """
    p = cfg.episode_stage.get("pseudo_labels")
    if not p:
        return
    oof = pd.read_parquet(p["file"])
    sel = pd.read_parquet(p.get("select_file", p["file"]))
    agree = (sel.stage_decoded == sel.stage_label).groupby(sel.episode_index).mean()
    eligible = set(split["train"]) | set(split["val"])
    eps = [int(e) for e in agree[agree < float(p["max_agreement"])].index if int(e) in eligible]
    for ep in eps:
        d = oof[oof.episode_index == ep]
        cache.stage[cache.row_start[ep] + d.frame_index.to_numpy()] = d.stage_decoded.to_numpy()
    print(f"[episode-stage] pseudo-labeled {len(eps)} episodes from {p['file']}")


def _extra_train_labels(cfg: Config, cache, split: dict, keep_out: set[int]) -> dict[int, float]:
    """Self-training: label more train episodes from `episode_stage.extra_train_labels` (segments format).
    Only train-split episodes, never one in the seed file (labels.segments_override) or in keep_out.
    Returns {episode: loss weight} (episode_stage.extra_train_weight, default 1)."""
    path = cfg.episode_stage.get("extra_train_labels")
    if not path:
        return {}
    segs = json.loads(open(path).read())
    over = cfg.labels.get("segments_override")
    seed = {int(k) for k in json.loads(open(over).read()) if not k.startswith("_")} if over else set()
    train = set(split["train"])
    eps = sorted(int(k) for k in segs if not k.startswith("_") and int(k) in train and int(k) not in seed | keep_out)
    names = list(cfg.stages.names)
    for ep in eps:
        stage, _ = episode_labels(cache.length[ep], segs[str(ep)], names, cache.alpha, "linear")
        cache.stage[cache.row_start[ep]:cache.row_start[ep] + cache.length[ep]] = stage
    w = float(cfg.episode_stage.get("extra_train_weight", 1.0))
    print(f"[episode-stage] self-training: {len(eps)} extra train episodes from {path}, loss weight {w}")
    return {ep: w for ep in eps}


def train_episode_stage(cfg: Config, report_splits: tuple[str, ...] = ("val", "test")) -> dict:
    device, split, cache = setup(cfg)
    fps, sub = int(cfg.get("fps", 30)), int(cfg.episode_stage.subsample)
    out = run_dir(cfg) / "episode_stage"
    out.mkdir(parents=True, exist_ok=True)
    _apply_pseudo_labels(cfg, cache, split)
    # excluded episodes (labels judged wrong) are left out of training and of checkpoint selection;
    # test is always scored on every episode
    drop = _excluded(cfg, split)
    train_eps = [e for e in split["train"] if e not in drop]
    val_eps = [e for e in split["val"] if e not in drop]
    if drop:
        print(f"[episode-stage] excluding {len(split['train']) - len(train_eps)} train / "
              f"{len(split['val']) - len(val_eps)} val episodes")
    result = {"excluded_train_episodes": len(split["train"]) - len(train_eps),
              "excluded_val_episodes": len(split["val"]) - len(val_eps)}
    path = cfg.episode_stage.get("exclude_file")
    extra = _extra_train_labels(cfg, cache, split, set(json.loads(open(path).read())) if path else set())
    train_eps += [ep for ep in extra if ep not in set(train_eps)]
    data, n = _episode_data(cache, cfg), len(cache.stage_names)
    model = _fit(cfg, data, n, train_eps, val_eps, out, device, ep_weight=extra)
    if extra:
        result["extra_train_episodes"] = len(extra)
    for name in report_splits:
        preds = predict_episodes(model, data, split[name], sub, _decode_kw(cfg), device)
        preds.to_parquet(out / f"predictions_{name}.parquet")
        m = score(preds, n, fps)
        (out / f"metrics_{name}.json").write_text(json.dumps(m, indent=1))
        result[name] = {k: {"accuracy": round(v["accuracy"], 4),
                            "accuracy_excl_1s_boundary": round(v["accuracy_excl_1s_boundary"], 4)} for k, v in m.items()}
    return result


def out_of_fold(cfg: Config, folds: int = 5) -> pd.DataFrame:
    """Predict every train+val episode with a model that never saw it (k-fold); test is left alone.

    Returns per-episode agreement between the decoded prediction and the dataset labels, used to
    find episodes whose labels are likely wrong.
    """
    device, split, cache = setup(cfg)
    _apply_pseudo_labels(cfg, cache, split)
    fps, sub = int(cfg.get("fps", 30)), int(cfg.episode_stage.subsample)
    out = run_dir(cfg) / "episode_stage_oof"
    out.mkdir(parents=True, exist_ok=True)
    data, n = _episode_data(cache, cfg), len(cache.stage_names)
    pool = np.random.default_rng(int(cfg.get("seed", 42))).permutation(split["train"] + split["val"]).tolist()
    parts = [pool[k::folds] for k in range(folds)]
    preds = []
    for k, held in enumerate(parts):
        rest = [e for e in pool if e not in set(held)]
        model = _fit(cfg, data, n, rest, None, out, device, tag=f"_fold{k}")
        preds.append(predict_episodes(model, data, held, sub, _decode_kw(cfg), device))
    preds = pd.concat(preds, ignore_index=True)
    preds.to_parquet(out / "predictions_oof.parquet")
    agree = (preds.assign(ok=preds.stage_decoded == preds.stage_label)
             .groupby("episode_index").ok.mean().rename("agreement").sort_values())
    agree.to_csv(out / "agreement.csv")
    print(f"[episode-stage oof] overall agreement {float((preds.stage_decoded == preds.stage_label).mean()):.4f}; "
          f"episodes below 0.7: {int((agree < 0.7).sum())} of {len(agree)}")
    return agree


def predictions_to_segments(preds: pd.DataFrame, stage_names: list[str], col: str = "stage_decoded") -> dict:
    """Per-frame stage predictions -> {episode: [names, starts, ends]} (the cache's segments.json format)."""
    out = {}
    for ep, d in preds.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        f, s = d["frame_index"].to_numpy(), d[col].to_numpy()
        cut = np.flatnonzero(np.diff(s)) + 1
        starts, ends = np.r_[0, cut], np.r_[cut, len(s)]
        runs = [(int(s[a]), int(f[a]), int(f[b - 1]) + 1) for a, b in zip(starts, ends) if s[a] < len(stage_names)]
        out[int(ep)] = [[stage_names[k] for k, _, _ in runs], [a for _, a, _ in runs], [b for _, _, b in runs]]
    return out


def write_relabeled_segments(oof_file: str, select_file: str, max_agreement: float, stage_names: list[str],
                             out_file: str) -> int:
    """Relabeled segments for train/val episodes whose dataset-label agreement is below max_agreement."""
    oof, sel = pd.read_parquet(oof_file), pd.read_parquet(select_file)
    agree = (sel.stage_decoded == sel.stage_label).groupby(sel.episode_index).mean()
    eps = set(int(e) for e in agree[agree < max_agreement].index)
    segs = predictions_to_segments(oof[oof.episode_index.isin(eps)], stage_names)
    open(out_file, "w").write(json.dumps(segs))
    return len(segs)


@torch.no_grad()
def ensemble_predict(cfg: Config, run_names: list[str], split_name: str = "test", *,
                     confidence: bool = False) -> pd.DataFrame:
    """Average the per-step stage probabilities of several trained runs, then decode in order.
    The runs must share cfg's episode_stage model and input settings. confidence=True adds a `confidence`
    column: the averaged probability of the most likely class at that step. Runs with a hold head add `p_hold`, the
    averaged hold probability."""
    device, split, cache = setup(cfg)
    e = cfg.episode_stage
    sub = int(e.subsample)
    data, n = _episode_data(cache, cfg), len(cache.stage_names)
    models = []
    for name in run_names:
        sd = torch.load(run_dir(cfg).parent / name / "episode_stage" / "best.pt", map_location=device)["model"]
        hold = any(k.startswith("hold.") for k in sd)       # trained with a hold head (seed labels with `_hold`)
        m = EpisodeStageModel(data.dim, n, int(e.hidden), int(e.layers), float(e.dropout), hold=hold).to(device).eval()
        m.load_state_dict(sd)
        models.append(m)
    if len({m.hold is None for m in models}) > 1:
        raise ValueError(f"runs {run_names}: some have a hold head, some not; ensemble runs of one recipe")
    with_hold = models[0].hold is not None
    kw = _decode_kw(cfg)
    rows = []
    for ep in split[split_name]:
        steps = data.steps(ep, sub)
        x, _, lengths = _batch([data.sequence(ep, steps)], device)
        if with_hold:
            outs = [m.forward_hold(x, lengths) for m in models]
            probs = np.mean([torch.softmax(lg[0], -1).cpu().numpy() for lg, _ in outs], 0)
            p_hold = np.mean([torch.sigmoid(hl[0]).cpu().numpy() for _, hl in outs], 0)
        else:
            probs = np.mean([torch.softmax(m(x, lengths)[0], -1).cpu().numpy() for m in models], 0)
        decoded = ordered_viterbi(probs, **kw)
        frame = np.arange(cache.length[ep])
        at = np.minimum(frame // sub, len(steps) - 1)
        d = pd.DataFrame({"episode_index": ep, "frame_index": frame,
                          "stage_label": cache.stage[cache.row_start[ep] + frame],
                          "stage_pred": probs.argmax(-1)[at], "stage_decoded": decoded[at]})
        if confidence:
            d["confidence"] = probs.max(-1)[at]
        if with_hold:
            d["p_hold"] = p_hold[at]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def confident_segments(preds: pd.DataFrame, stage_names: list[str], keep_frac: float,
                       exclude: set[int] = frozenset()) -> tuple[dict, pd.Series]:
    """Self-training labels from ensemble predictions with a `confidence` column: episodes not in `exclude`
    whose decoded stages include every stage, the most confident `keep_frac` of them by mean confidence.
    Returns ({episode: [names, starts, ends]}, mean confidence of every candidate episode)."""
    preds = preds[~preds["episode_index"].isin(set(exclude))]
    full = set(range(len(stage_names)))
    complete = preds.groupby("episode_index")["stage_decoded"].agg(lambda s: full <= set(s.tolist()))
    conf = preds.groupby("episode_index")["confidence"].mean()
    ranked = conf[complete[conf.index]].sort_values(ascending=False)
    keep = ranked.index[:int(round(keep_frac * len(ranked)))]
    return predictions_to_segments(preds[preds["episode_index"].isin(keep)], stage_names), conf
