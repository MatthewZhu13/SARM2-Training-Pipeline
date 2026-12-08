"""Is the MoE router actually used? Expert choices of a trained SARM2 reward model on test episodes.

The reward model has one gate network per stage group (cfg.stages.groups + dummy); each picks the top-k of
E experts for every time step. This hooks the gate networks, runs the test windows exactly as `eval` does,
and reports per group:
  share           fraction of top-k picks going to each expert
  effective_n     exp(entropy of `share`): about E if picks are spread evenly, 1 if one expert does everything
  top_weight      mean weight of the strongest of the k picked experts (0.5 = the two are mixed equally)
  overlap         how many experts each pair of groups have in common among their top 3 (specialisation)

    python -m sarm_pipeline.router --run sarm_hand [--stride 10] --out reports/router
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import sarm2
from .config import load_config
from .dataset import WindowDataset


@torch.no_grad()
def router_usage(run: str, stride: int, split: str = "test") -> dict:
    from .evaluate import load_models
    from .train import input_kwargs, setup, to_device
    cfg = load_config(Path("runs") / run / "config.json", ["train.gpu_mem_fraction=0.3"])
    device, sp, cache = setup(cfg)
    models = load_models(cfg, cache, device)
    reward, stage = models["reward"], models["stage"]
    w = cfg.window
    groups = sarm2.stage_groups(cfg).to(device)
    E, k = reward.num_experts, reward.top_k
    picks = [np.zeros(E) for _ in range(reward.num_gates)]
    top_w = [[] for _ in range(reward.num_gates)]

    def hook(g):
        def fn(_m, _inp, out):
            probs = F.softmax(out, dim=-1)
            sc, ix = torch.topk(probs, k=k, dim=-1)
            picks[g] += np.bincount(ix.flatten().cpu().numpy(), minlength=E)
            top_w[g].extend((sc[:, 0] / sc.sum(-1)).cpu().tolist())
        return fn

    handles = [net.register_forward_hook(hook(g)) for g, net in enumerate(reward.gate_nets)]
    stage_emb, task_emb = cache.stage_emb.to(device), cache.task_emb.to(device)
    for ep in sp[split]:
        start, length = cache.row_start[ep], cache.length[ep]
        ds = WindowDataset(cache, [ep], "reward", w.n_obs_steps, w.frame_gap, **input_kwargs(cfg),
                           anchors=np.arange(start, start + length, stride))
        for b in DataLoader(ds, batch_size=256):
            sarm2.reward_forward(reward, stage, to_device(b, device), stage_emb, task_emb, groups,
                                 w.n_obs_steps, finetune_stage=False)
    for h in handles:
        h.remove()

    names = list(cfg.stages.groups) + ["dummy"]
    out = {"run": run, "num_experts": E, "top_k": k, "groups": {}}
    tops = {}
    for g, name in enumerate(names[:reward.num_gates]):
        if picks[g].sum() == 0:
            out["groups"][name] = {"tokens": 0}
            continue
        share = picks[g] / picks[g].sum()
        nz = share[share > 0]
        out["groups"][name] = {"tokens": int(picks[g].sum() // k), "share": [round(float(s), 3) for s in share],
                               "effective_n": round(float(np.exp(-(nz * np.log(nz)).sum())), 2),
                               "top_weight": round(float(np.mean(top_w[g])), 3)}
        tops[name] = set(np.argsort(-share)[:3].tolist())
    out["overlap_top3"] = {f"{a}|{b}": len(tops[a] & tops[b]) for i, a in enumerate(tops) for b in list(tops)[i + 1:]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--out", default="reports/router")
    args = ap.parse_args()
    o = Path(args.out)
    o.mkdir(parents=True, exist_ok=True)
    for run in args.run:
        r = router_usage(run, args.stride)
        (o / f"{run}.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
