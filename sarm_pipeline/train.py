"""Training for the two SARM2 models: the stage estimator first, then the reward model.

Both use the same loop: a fixed step budget, AdamW with linear warmup then cosine decay
(over exactly that budget), gradient clipping, validation every `val_every` steps on a
fixed set of windows, and checkpoints:
  best.pt    lowest validation loss so far (overwritten when it improves)
  latest.pt  most recent state, for resuming (`--resume`)
Metrics go to <run>/<model>/metrics.jsonl.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import sarm2
from .config import Config
from .dataset import (KINDS, Cache, WindowDataset, build_manifest, fixed_anchors, load_cache, motion_lags,
                      require_labels)
from .embed import pick_device


def run_dir(cfg: Config) -> Path:
    return Path(cfg.output_dir) / cfg.run_name


def load_split(cfg: Config) -> dict[str, list[int]]:
    """The saved split. With split.exclude_episodes_file, the listed episodes are removed from every part
    (train, val, test) before anything uses them; the assignment of the remaining episodes is unchanged."""
    path = Path(cfg.split.file)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run the `prep` step first")
    split = json.loads(path.read_text())
    ex = cfg.split.get("exclude_episodes_file")
    if ex:
        listed = json.loads(Path(ex).read_text())
        drop = set(listed.get("incomplete", []) if isinstance(listed, dict) else listed)
        for part in ("train", "val", "test"):
            split[part] = [e for e in split[part] if e not in drop]
        split["excluded"] = sorted(drop)
    return split


def setup(cfg: Config, write: bool = True) -> tuple[torch.device, dict, Cache]:
    """Device, split and cache for a run. write=False leaves the run directory untouched (read-only users of a
    trained run, e.g. scripts/augment_episode.py); the default writes config.json, split.json, label_stats.json."""
    device = pick_device(cfg.train.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(cfg.train.gpu_mem_fraction))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if device.type == "mps":
        # eval-mode TransformerEncoder with a padding mask uses nested tensors, which MPS lacks
        torch.backends.mha.set_fastpath_enabled(False)
    split = load_split(cfg)
    cache = load_cache(cfg.cache_dir, list(cfg.dataset.cameras), list(cfg.stages.names), cfg.labels.progress,
                       split["train"], segments_override=cfg.labels.get("segments_override"),
                       fixed_shares=cfg.labels.get("fixed_shares"), text_file=cfg.stages.get("text_file", "text.pt"),
                       motion=cfg_motion(cfg))
    if not write:
        return device, split, cache
    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1))
    (out / "split.json").write_text(json.dumps(split, indent=1))
    (out / "label_stats.json").write_text(json.dumps({
        "progress_mode": cfg.labels.progress, "segments_override": cfg.labels.get("segments_override"),
        "stage_shares": cache.alpha.tolist(),
        **({"fixed_shares": dict(cfg.labels.fixed_shares)} if cfg.labels.get("fixed_shares") else {}),
        "state_mean": cache.state_mean.tolist(), "state_std": cache.state_std.tolist(),
        **({"motion_scale": cache.motion_scale.tolist()} if cache.motion_scale is not None else {}),
        "git_commit": _git_commit()}, indent=1))
    return device, split, cache


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def to_device(batch: dict, device: torch.device) -> dict:
    # non_blocking is only safe on CUDA; on MPS it can read the CPU buffer after it is reused
    return {k: v.to(device, non_blocking=device.type == "cuda") for k, v in batch.items()}


def make_optimizer(params, optim: Config, steps: int):
    opt = torch.optim.AdamW(params, lr=optim.lr, betas=tuple(optim.betas), eps=optim.eps,
                            weight_decay=optim.weight_decay)
    warmup = min(int(optim.warmup_steps), max(steps - 1, 1))
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=1e-6 / optim.lr, end_factor=1.0, total_iters=warmup),
        # opensarm's act_pri config decays over 80k steps but trains 16k; here the decay matches the budget.
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps - warmup, 1), eta_min=0.0),
    ], milestones=[warmup])
    return opt, sched


def _forever(loader):
    while True:
        yield from loader


def fit(name: str, cfg: Config, out: Path, models: dict[str, torch.nn.Module], params: list, optim: Config,
        steps: int, train_loader: DataLoader, step_fn: Callable, val_fn: Callable, device: torch.device,
        resume: bool) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    opt, sched = make_optimizer(params, optim, steps)
    start, best, since_best = 0, float("inf"), 0
    if resume and (out / "latest.pt").exists():
        ckpt = torch.load(out / "latest.pt", map_location=device)
        for key, model in models.items():
            model.load_state_dict(ckpt["models"][key])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        start, best, since_best = ckpt["step"], ckpt["best"], ckpt.get("since_best", 0)
        print(f"[{name}] resumed at step {start}, best val {best:.5f}")

    def save(path: Path, step: int):
        torch.save({"models": {k: m.state_dict() for k, m in models.items()}, "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "step": step, "best": best, "since_best": since_best,
                    "config": cfg.to_dict()}, path)

    log = open(out / "metrics.jsonl", "a")

    def write(record: dict):
        log.write(json.dumps(record) + "\n")
        log.flush()

    batches = _forever(train_loader)
    t0, step = time.time(), start
    patience = cfg.train.early_stop_patience
    for step in range(start + 1, steps + 1):
        for m in models.values():
            m.train()
        batch = to_device(next(batches), device)
        loss, logs = step_fn(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip).item()
        opt.step()
        sched.step()
        if not np.isfinite(logs["loss"]):
            raise FloatingPointError(f"[{name}] non-finite loss at step {step}: {logs}")

        if step % cfg.train.log_every == 0 or step == 1:
            rate = (step - start) / (time.time() - t0)
            rec = {"step": step, "split": "train", "lr": sched.get_last_lr()[0], "grad_norm": grad_norm,
                   "steps_per_s": rate, **logs}
            write(rec)
            print(f"[{name}] step {step}/{steps} loss {logs['loss']:.4f} lr {rec['lr']:.2e} "
                  f"{rate:.1f} it/s eta {(steps - step) / max(rate, 1e-9) / 60:.1f} min", flush=True)

        if step % cfg.train.val_every == 0 or step == steps:
            for m in models.values():
                m.eval()
            with torch.no_grad():
                val = val_fn()
            improved = val["val_loss"] < best
            if improved:
                best, since_best = val["val_loss"], 0
                save(out / "best.pt", step)
            else:
                since_best += 1
            write({"step": step, "split": "val", "best": best, **val})
            print(f"[{name}] val step {step}: " + ", ".join(f"{k} {v:.4f}" for k, v in val.items())
                  + (" (best)" if improved else ""), flush=True)
            if patience and since_best >= patience:
                print(f"[{name}] early stop: no improvement in {patience} checks")
                break

        if step % cfg.train.save_every == 0 or step == steps:
            save(out / "latest.pt", step)
    save(out / "latest.pt", step)
    log.close()
    summary = {"model": name, "steps": step, "best_val_loss": best,
               "minutes": (time.time() - t0) / 60}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def _loader(ds: WindowDataset, batch_size: int, cfg: Config, shuffle: bool) -> DataLoader:
    workers = int(cfg.train.num_workers)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=shuffle, num_workers=workers,
                      persistent_workers=workers > 0, pin_memory=torch.cuda.is_available())


def _drop_excluded(cfg: Config, episodes: list[int], who: str) -> list[int]:
    """train.exclude_episodes_file: episodes never trained on (e.g. the `incomplete` list of labels/smooth_*.json:
    failed demos and episodes whose labels miss a stage)."""
    path = cfg.train.get("exclude_episodes_file")
    if not path:
        return episodes
    listed = json.loads(Path(path).read_text())
    drop = set(listed.get("incomplete", listed.get("episodes", [])) if isinstance(listed, dict) else listed)
    kept = [e for e in episodes if e not in drop]
    print(f"[{who}] excluding {len(episodes) - len(kept)} episodes listed in {path}")
    return kept


def cfg_motion(cfg: Config) -> tuple[int, int] | None:
    """(step, K) of the fine joint motion input (window.motion_hz / motion_s), None when off."""
    return motion_lags(float(cfg.window.get("motion_hz", 0) or 0), float(cfg.window.get("motion_s", 1.0)),
                       int(cfg.get("fps", 30)))


def regress_kwargs(cfg: Config) -> dict:
    """Regression augmentations window.jump_prob / undo_prob (+ jump_s), only the ones that are on (dataset.py)."""
    w, kw = cfg.window, {}
    for key in ("jump_prob", "undo_prob"):
        if float(w.get(key, 0) or 0) > 0:
            kw[key] = float(w[key])
    if "jump_prob" in kw:
        kw["jump_s"] = tuple(float(x) for x in w.get("jump_s", (5.0, 30.0)))
    return kw


def input_kwargs(cfg: Config) -> dict:
    """WindowDataset options that change the model's inputs (must match between training and labeling)."""
    kw = {"elapsed_time": bool(cfg.window.get("elapsed_time", False)), "fps": int(cfg.get("fps", 30))}
    if cfg_motion(cfg):
        kw.update(motion_hz=float(cfg.window.motion_hz), motion_s=float(cfg.window.get("motion_s", 1.0)))
    return kw


def class_weights(cfg: Config, cache: Cache, episodes: list[int], device) -> torch.Tensor | None:
    """stage_model.class_weight: "sqrt_inv" weights each stage by 1/sqrt(its share of training frames),
    normalised so the average frame weight is 1 (short stages like the slide count more)."""
    if cfg.stage_model.get("class_weight", "none") != "sqrt_inv":
        return None
    rows = np.concatenate([np.arange(cache.row_start[e], cache.row_start[e] + cache.length[e]) for e in episodes])
    counts = np.bincount(cache.stage[rows], minlength=len(cache.stage_names)).astype(np.float64)
    freq = counts / counts.sum()
    w = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(freq, 1e-9)), 0.0)
    w = w / (freq * w).sum()
    print("[weights] stage class weights", np.round(w, 2).tolist())
    return torch.tensor(w, dtype=torch.float32, device=device)


def train_stage(cfg: Config, resume: bool = False) -> dict:
    device, split, cache = setup(cfg)
    w = cfg.window
    torch.manual_seed(int(cfg.train.get("seed", cfg.split.seed)))   # train.seed: repeat runs, same split + val set
    stage_eps = _drop_excluded(cfg, split["train"], "stage")
    require_labels(cache, stage_eps + split["val"], "train-stage")
    train_ds = WindowDataset(cache, stage_eps, "stage", w.n_obs_steps, w.frame_gap,
                             stage_window=cfg.stage_model.window, **input_kwargs(cfg),
                             soft_boundary_s=float(cfg.stage_model.get("soft_boundary_s", 0.0)))
    val_ds = WindowDataset(cache, split["val"], "stage", w.n_obs_steps, w.frame_gap, **input_kwargs(cfg),
                           anchors=fixed_anchors(cache, split["val"], cfg.train.val_anchors, cfg.split.seed))
    emb_dim = next(iter(cache.emb.values())).shape[1]
    model = sarm2.build_stage_model(cfg, emb_dim, sarm2.state_dim(cfg, cache), len(cache.cameras)).to(device)
    cw = class_weights(cfg, cache, stage_eps, device)
    groups = sarm2.stage_groups(cfg).to(device)
    alpha_class = float(cfg.stage_model.alpha_class_loss)
    val_loader = _loader(val_ds, 256, cfg, shuffle=False)

    def step_fn(batch):
        return sarm2.stage_loss(model, batch, groups, alpha_class, cw)

    def val_fn():
        losses, correct, n = [], 0, 0
        for batch in val_loader:
            batch = to_device(batch, device)
            loss, logs = sarm2.stage_loss(model, batch, groups, alpha_class)
            losses.append(loss.item() * len(batch["row"]))
            correct += logs["acc"] * len(batch["row"])
            n += len(batch["row"])
        return {"val_loss": sum(losses) / n, "val_acc": correct / n}

    print(f"[stage] train {len(train_ds)} anchors from {len(split['train'])} episodes, "
          f"val {len(val_ds)} anchors, device {device}")
    return fit("stage", cfg, run_dir(cfg) / "stage", {"stage": model}, list(model.parameters()),
               cfg.stage_model.optim, int(cfg.stage_model.steps),
               _loader(train_ds, cfg.stage_model.batch_size, cfg, shuffle=True), step_fn, val_fn, device, resume)


def load_stage_model(cfg: Config, cache: Cache, device: torch.device, path: Path | None = None):
    path = path or run_dir(cfg) / "stage" / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; train the stage estimator first")
    emb_dim = next(iter(cache.emb.values())).shape[1]
    model = sarm2.build_stage_model(cfg, emb_dim, sarm2.state_dim(cfg, cache), len(cache.cameras)).to(device)
    model.load_state_dict(torch.load(path, map_location=device)["models"]["stage"])
    return model


def _manifest(cfg: Config, ds: WindowDataset, train_eps: list[int]) -> dict:
    """Load or build runs/<run>/reward/augment_manifest.npz (see dataset.build_manifest)."""
    w = cfg.window
    seed = int(w.get("augment_seed", cfg.split.seed))
    variants = int(w.get("augment_variants", 3))
    settings = {"seed": seed, "variants": variants, "episodes": sorted(int(e) for e in train_eps),
                "n_obs_steps": int(w.n_obs_steps), "frame_gap": int(w.frame_gap),
                "rewind": [int(w.max_rewind_steps), float(w.rewind_prob)],
                "stall_prob": float(w.get("stall_prob", 0.0)), "splice_prob": float(w.get("splice_prob", 0.0)),
                "splice_s": list(w.get("splice_s", (5.0, 30.0)))}
    # jump / undo only when on, so manifests of runs without them keep their settings (and are reused)
    settings.update({k: list(v) if k == "jump_s" else v for k, v in regress_kwargs(cfg).items()})
    out = run_dir(cfg) / "reward"
    out.mkdir(parents=True, exist_ok=True)
    path, meta_path = out / "augment_manifest.npz", out / "augment_manifest.json"
    if path.exists() and meta_path.exists() and json.loads(meta_path.read_text())["settings"] == settings:
        z = np.load(path)
        m = {k: z[k] for k in ("anchor", "frames", "targets", "kind")}
        print(f"[reward] reusing {path} ({len(m['anchor'])} samples)")
        return m
    t0 = time.time()
    m = build_manifest(ds, seed, variants)
    np.savez_compressed(path, **{k: m[k] for k in ("anchor", "frames", "targets", "kind")})
    counts = {name: int((m["kind"] == k).sum()) for k, name in enumerate(KINDS)
              if k < 4 or f"{name}_prob" in settings or (m["kind"] == k).any()}
    digest = hashlib.sha256(m["frames"].tobytes() + m["targets"].tobytes()).hexdigest()
    meta_path.write_text(json.dumps({"settings": settings, "samples": len(m["anchor"]), "counts": counts,
                                     "sha256_frames_targets": digest}, indent=1))
    print(f"[reward] built {path}: {len(m['anchor'])} samples {counts} in {time.time() - t0:.0f}s")
    return m


def train_reward(cfg: Config, resume: bool = False) -> dict:
    device, split, cache = setup(cfg)
    w, rm = cfg.window, cfg.reward_model
    torch.manual_seed(int(cfg.train.get("seed", cfg.split.seed)))   # train.seed: repeat runs, same split + val set
    train_eps = _drop_excluded(cfg, split["train"], "reward")
    require_labels(cache, train_eps + split["val"], "train-reward")
    if rm.get("train_episodes_file"):            # e.g. smooth episodes only (sarm_pipeline/smoothness.py)
        listed = json.loads(Path(rm.train_episodes_file).read_text())
        keep = set(listed["episodes"] if isinstance(listed, dict) else listed)   # labels/smooth_*.json or a list
        train_eps = [e for e in train_eps if e in keep]
        print(f"[reward] training on {len(train_eps)}/{len(split['train'])} train episodes from {rm.train_episodes_file}")
    train_ds = WindowDataset(cache, train_eps, "reward", w.n_obs_steps, w.frame_gap,
                             max_rewind_steps=w.max_rewind_steps, rewind_prob=w.rewind_prob,
                             stall_prob=float(w.get("stall_prob", 0.0)), splice_prob=float(w.get("splice_prob", 0.0)),
                             splice_s=tuple(w.get("splice_s", (5.0, 30.0))), **input_kwargs(cfg),
                             soft_boundary_s=float(cfg.stage_model.get("soft_boundary_s", 0.0)), **regress_kwargs(cfg))
    if regress_kwargs(cfg):
        print(f"[reward] regression augmentation: {regress_kwargs(cfg)} (stall {train_ds.stall_prob}, "
              f"splice {train_ds.splice_prob}; rewind prob {train_ds.rewind_prob} on the rest)")
    if w.get("augment_manifest"):                # fixed, seeded augmented training set (reproducible, inspectable)
        train_ds.use_manifest(_manifest(cfg, train_ds, train_eps))
    val_ds = WindowDataset(cache, split["val"], "reward", w.n_obs_steps, w.frame_gap, **input_kwargs(cfg),
                           anchors=fixed_anchors(cache, split["val"], cfg.train.val_anchors, cfg.split.seed))
    emb_dim = next(iter(cache.emb.values())).shape[1]
    stage_model = load_stage_model(cfg, cache, device)
    reward_model = sarm2.build_reward_model(cfg, emb_dim, sarm2.state_dim(cfg, cache), len(cache.cameras)).to(device)
    cw = class_weights(cfg, cache, train_eps, device)
    finetune = bool(rm.finetune_stage_model)
    if not finetune:
        for p in stage_model.parameters():
            p.requires_grad_(False)
    groups = sarm2.stage_groups(cfg).to(device)
    stage_emb, task_emb = cache.stage_emb.to(device), cache.task_emb.to(device)
    params = list(reward_model.parameters()) + (list(stage_model.parameters()) if finetune else [])
    val_loader = _loader(val_ds, 256, cfg, shuffle=False)

    def forward(batch, finetune_stage):
        return sarm2.reward_forward(reward_model, stage_model, batch, stage_emb, task_emb, groups,
                                    w.n_obs_steps, finetune_stage)

    def step_fn(batch):
        if not finetune:
            stage_model.eval()
        out = forward(batch, finetune)
        return sarm2.reward_loss(out, batch, groups, rm.moe.alpha_auxiliary, finetune, rm.stage_loss_weight, cw)

    def val_fn():
        se, n_slots, abs_err, correct, n = 0.0, 0, 0.0, 0, 0
        for batch in val_loader:
            batch = to_device(batch, device)
            out = forward(batch, False)
            valid = torch.arange(out["r"].shape[1], device=device)[None] < batch["length"][:, None]
            err = (out["r"] - (1.0 - batch["progress"]))[valid]
            se += (err ** 2).sum().item()
            n_slots += valid.sum().item()
            abs_err += (sarm2.progress_at_anchor(out, w.n_obs_steps)
                        - batch["progress"][:, w.n_obs_steps]).abs().sum().item()
            correct += (out["logits"].argmax(-1) == batch["stage"]).sum().item()
            n += len(batch["row"])
        return {"val_loss": se / n_slots, "val_anchor_mae": abs_err / n, "val_stage_acc": correct / n}

    print(f"[reward] train {len(train_ds)} anchors from {len(split['train'])} episodes, "
          f"val {len(val_ds)} anchors, finetune stage model: {finetune}, device {device}")
    return fit("reward", cfg, run_dir(cfg) / "reward", {"reward": reward_model, "stage": stage_model}, params,
               rm.optim, int(rm.steps), _loader(train_ds, rm.batch_size, cfg, shuffle=True), step_fn, val_fn,
               device, resume)
