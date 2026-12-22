"""Step 1 of knowledge-priced allocation: per-group damage curves around uniform Wanda.

For each group (attention or MLP of one decoder layer), set that group alone to sparsity s while every
other group stays at the uniform 50% Wanda model, and measure:
  fact NLL   per-fact NLL of the target token on the dense-known recall facts (split into fit/test later)
  C4 loss    held-out C4 validation docs (same 64 x 256 docs as the C4 control)
  wiki loss  WikiText-2 TRAIN windows (not the test split used for reported perplexity)

No re-pruning per point: Wanda never updates weights, so a group at any sparsity is dense weights
masked by Wanda's per-row ranking of |W| * ||x||. The pruned model's weights already fix the 50%
mask; the input norms ||x|| are re-collected from the pruned model itself (inputs to each layer come
from the pruned layers before it, as in sequential Wanda). Going above 50% drops the lowest-scoring
KEPT weights; going below 50% restores the highest-scoring PRUNED weights, so s = 0.5 reproduces the
uniform model exactly and every curve is nested.
"""
import time

import numpy as np
import torch
import torch.nn as nn

from .layerwrapper import WrappedGPT
from .weight_mix import PARTS


@torch.no_grad()
def input_norms(model, calib, dev):
    """Wanda's scaler_row (mean squared input norm per input feature) for every decoder linear."""
    wrapped, hooks = {}, []
    for i, layer in enumerate(model.model.layers):
        for n, m in layer.named_modules():
            if isinstance(m, nn.Linear):
                w = wrapped[f"model.layers.{i}.{n}"] = WrappedGPT(m)
                hooks.append(m.register_forward_hook(lambda mod, inp, out, w=w: w.add_batch(inp[0].data, out.data)))
    use_cache = model.config.use_cache
    model.config.use_cache = False
    try:
        for ids, _ in calib:
            model(ids.to(dev))
    finally:
        for h in hooks:
            h.remove()
        model.config.use_cache = use_cache
    return {k: w.scaler_row.clone() for k, w in wrapped.items()}


class GroupSparsity:
    """Set one group of the pruned model to sparsity s (nested around its own mask); undo with reset()."""

    def __init__(self, pruned, dense, norms):
        self.pruned, self.dense, self.norms = pruned, dense, norms
        self.backup = {}

    @torch.no_grad()
    def apply(self, layer, part, s):
        for sub in PARTS[part]:
            name = f"model.layers.{layer}.{sub}"
            wp = self.pruned.get_submodule(name).weight
            wd = self.dense.get_submodule(name).weight.to(wp.device)
            self.backup[name] = wp.detach().clone()
            kept = wp != 0
            cur = 1 - kept.float().mean().item()  # this matrix's current sparsity
            score = wd.float().abs() * self.norms[name].to(wp.device).sqrt().reshape(1, -1)
            inf = torch.tensor(float("inf"), device=wp.device)
            key = torch.where(kept, inf, score) if s <= cur else torch.where(kept, score, -inf)
            k = int(wp.shape[1] * (1 - s))
            idx = torch.topk(key, k, dim=1).indices
            new = torch.zeros_like(wp)
            new.scatter_(1, idx, wd.gather(1, idx))
            wp.copy_(new)

    @torch.no_grad()
    def reset(self):
        for name, w in self.backup.items():
            self.pruned.get_submodule(name).weight.copy_(w)
        self.backup.clear()


def sweep(pruned, dense, tokenizer, facts, c4_docs, wiki_docs, dev, norms, levels=(0.3, 0.6, 0.7),
          n_layers=32, log=print, base=None, offsets=None, score_fn=None, extra_fn=None,
          shard=(0, 1)):
    """Rows: base model + one per (layer, part, level), each with per-fact NLL, C4 loss, wiki loss.

    base: {"attn": [...], "mlp": [...]} sparsity of each group in the pruned model (default 0.5 everywhere).
    offsets: if given, each group is moved to base + offset instead of the absolute `levels`.
    score_fn: if given, called with the pruned model at each point instead of the default scores; returns a dict.
    extra_fn: like score_fn, but its scores are added to the default ones.
    shard: (i, n) measures only every n-th setting starting at i, to split a sweep over containers (merge_shards).
    """
    from .recall_sets import final_ranks
    from .weight_mix import c4_loss

    def score():
        if score_fn is not None:
            return score_fn(pruned)
        _, p = final_ranks(pruned, tokenizer, facts, dev)
        return {"fact_nll": (-np.log(np.clip(p, 1e-12, None))).round(4).tolist(),
                "c4_loss": c4_loss(pruned, c4_docs, dev), "wiki_loss": c4_loss(pruned, wiki_docs, dev, batch_size=4),
                **(extra_fn(pruned) if extra_fn else {})}

    gs = GroupSparsity(pruned, dense, norms)
    rows = [dict(layer=None, part=None, s=0.5, **score())]
    t0 = time.time()
    base = base or {"attn": [0.5] * n_layers, "mlp": [0.5] * n_layers}
    if offsets is not None:
        cfgs = [(l, p, round(min(max(base[p][l] + o, 0.05), 0.95), 4)) for l in range(n_layers)
                for p in ("attn", "mlp") for o in offsets]
    else:
        cfgs = [(l, p, s) for l in range(n_layers) for p in ("attn", "mlp") for s in levels]
    cfgs = cfgs[shard[0]::shard[1]]
    rows[0].update(base_attn=base["attn"], base_mlp=base["mlp"])
    for i, (l, p, s) in enumerate(cfgs):
        gs.apply(l, p, s)
        try:
            rows.append(dict(layer=l, part=p, s=s, **score()))
        finally:
            gs.reset()
        if i % 16 == 0:
            r = rows[-1]
            vals = " ".join(f"{k} {np.mean(v):.4f}" for k, v in r.items() if k not in ("layer", "part", "s"))
            log(f"  [{i + 1}/{len(cfgs)}] L{l} {p} s={s}: {vals} ({time.time() - t0:.0f}s)")
    return rows


def merge_shards(shards, tol=0.005):
    """Rows of one sweep measured in shards, in the order a single container would give. Every shard scores
    the base model itself; they must agree, or the shards aren't comparable."""
    base = shards[0][0]
    for rows in shards[1:]:
        for k, v in base.items():
            if k.endswith(("_nll", "_loss")):
                assert abs(np.mean(v) - np.mean(rows[0][k])) < tol, f"shards disagree on the base model's {k}"
    rest = sorted((r for rows in shards for r in rows[1:]), key=lambda r: (r["layer"], r["part"], r["s"]))
    assert len({(r["layer"], r["part"], r["s"]) for r in rest}) == len(rest), "duplicate settings across shards"
    return [base] + rest
