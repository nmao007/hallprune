"""M2: mix dense and pruned weights, to find which layers cause a pruned model to forget facts.

WeightMixer copies the weights of chosen linear layers from a SOURCE model into a TARGET model of the
same architecture, in place, and can undo it exactly:

  restore   target = pruned, source = dense: put dense weights back into some blocks of the pruned
            model. Which blocks bring forgotten facts back? (what is NECESSARY to fix)
  reverse   target = dense, source = pruned: prune only some blocks of the dense model. Which blocks,
            pruned alone, make it forget? (what is SUFFICIENT to break)

Only the decoder's linear layers are pruned (norms, embeddings and lm_head are identical between the
dense and pruned models), so those are the only weights mixed. Llama's decoder linears have no bias and
share no weights, so a plain copy is safe.

    mixer = WeightMixer(target=pruned, source=dense)
    with mixer.mixed(linear_names([20, 21], "mlp")):
        ...   # pruned model with dense MLPs in layers 20-21
    # weights are back to the pruned ones here
"""
from contextlib import contextmanager

import numpy as np

import torch

PARTS = {
    "attn": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"),
    "mlp": ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"),
}
PARTS["both"] = PARTS["attn"] + PARTS["mlp"]


def linear_names(layers, part="both"):
    """Module names of the attention and/or MLP linears in the given decoder layers."""
    return [f"model.layers.{l}.{sub}" for l in layers for sub in PARTS[part]]


class WeightMixer:
    def __init__(self, target, source, backup_device=None):
        self.target, self.source = target, source
        self.backup_device = backup_device  # None: keep backups next to the weights
        self.backup = {}

    @torch.no_grad()
    def apply(self, names):
        """Copy source weights into the target for these modules (backing up the target's first)."""
        for n in names:
            tw = self.target.get_submodule(n).weight
            sw = self.source.get_submodule(n).weight
            assert tw.shape == sw.shape, n
            if n not in self.backup:
                self.backup[n] = tw.detach().to(self.backup_device or tw.device, copy=True)
            tw.copy_(sw.to(tw.device))

    @torch.no_grad()
    def reset(self):
        """Put every modified target weight back exactly as it was."""
        for n, w in self.backup.items():
            self.target.get_submodule(n).weight.copy_(w.to(self.target.get_submodule(n).weight.device))
        self.backup.clear()

    @contextmanager
    def mixed(self, names):
        self.apply(names)
        try:
            yield self.target
        finally:
            self.reset()


def sweep_configs(n_layers=32, block=8):
    """The M3 + M4 interventions: (label, direction, module names).

    M3  restore blocks of `block` layers x {attn, mlp, both}
    M4  restore single layers x {attn, mlp}; cumulative restore of layers 0..k; reverse (prune only)
        blocks x {attn, mlp, both} and single layers
    """
    cfgs = []
    blocks = [list(range(s, min(s + block, n_layers))) for s in range(0, n_layers, block)]
    for b in blocks:
        for part in ("attn", "mlp", "both"):
            cfgs.append((f"restore_block_{b[0]}-{b[-1]}_{part}", "restore", linear_names(b, part)))
    for l in range(n_layers):
        for part in ("attn", "mlp"):
            cfgs.append((f"restore_layer_{l}_{part}", "restore", linear_names([l], part)))
    for k in range(n_layers):
        cfgs.append((f"restore_upto_{k}", "restore", linear_names(range(k + 1))))
    for b in blocks:
        for part in ("attn", "mlp", "both"):
            cfgs.append((f"reverse_block_{b[0]}-{b[-1]}_{part}", "reverse", linear_names(b, part)))
    for l in range(n_layers):
        cfgs.append((f"reverse_layer_{l}_both", "reverse", linear_names([l])))
    return cfgs


def run_sweep(dense, pruned, tokenizer, facts, grp, dev, cfgs, log=print):
    """Evaluate every (label, direction, names) config on `facts` (the forgotten + kept facts).

    grp: {"forgotten": bool array, "kept": bool array} over `facts`.
    restore configs: share of forgotten facts the mixed model recalls (recovery) and of kept facts it
    still recalls. reverse configs: share of the pruned model's forgotten facts the mixed DENSE model
    also forgets (reproduced), and share of kept facts it loses.
    """
    import time

    from lib.recall_sets import final_ranks

    restore, reverse = WeightMixer(target=pruned, source=dense), WeightMixer(target=dense, source=pruned)
    fg, kp = grp["forgotten"], grp["kept"]

    def score(model):
        r, p = final_ranks(model, tokenizer, facts, dev)
        ok = r == 0
        return ok, r, p

    base_p, _, _ = score(pruned)
    base_d, _, _ = score(dense)
    assert not base_p[fg].any() and base_p[kp].all() and base_d[fg | kp].all(), "groups don't match the models"

    out, t0 = [], time.time()
    for i, (label, direction, names) in enumerate(cfgs):
        mixer = restore if direction == "restore" else reverse
        with mixer.mixed(names):
            ok, r, p = score(mixer.target)
        row = {"label": label, "direction": direction, "n_linears": len(names),
               "forgotten_rank_median": float(np.median(r[fg])), "forgotten_prob_mean": float(p[fg].mean())}
        if direction == "restore":
            row.update(recovery=float(ok[fg].mean()), kept_retained=float(ok[kp].mean()))
        else:
            row.update(reproduced=float((~ok[fg]).mean()), kept_lost=float((~ok[kp]).mean()))
        out.append(row)
        if i % 20 == 0:
            log(f"  [{i + 1}/{len(cfgs)}] {label}: " + ", ".join(f"{k}={v:.3f}" for k, v in row.items()
                                                                if isinstance(v, float)) + f" ({time.time() - t0:.0f}s)")
    return out


def summarize_sweep(rows, n_layers=32, block=8):
    """Text summary: blocks (M3), top single layers, cumulative curve, reverse blocks and layers (M4)."""
    by = {r["label"]: r for r in rows}
    lines = ["  M3 restore blocks             attn    mlp     both     (recovery / kept retained)"]
    for s in range(0, n_layers, block):
        b = f"{s}-{min(s + block, n_layers) - 1}"
        lines.append(f"    layers {b:6s}            " + "  ".join(
            f"{by[f'restore_block_{b}_{p}']['recovery']:.3f}/{by[f'restore_block_{b}_{p}']['kept_retained']:.2f}"
            for p in ("attn", "mlp", "both")))
    singles = sorted((r for r in rows if r["label"].startswith("restore_layer_")), key=lambda r: -r["recovery"])
    lines.append("  M4 top single-layer restores: " + ", ".join(
        f"{r['label'][14:]} {r['recovery']:.3f}" for r in singles[:8]))
    cum = [by[f"restore_upto_{k}"]["recovery"] for k in range(n_layers)]
    lines.append("  M4 cumulative restore 0..k:   " + " ".join(f"k{k}:{cum[k]:.2f}" for k in range(3, n_layers, 4)))
    lines.append("  M4 reverse blocks             attn    mlp     both     (reproduced / kept lost)")
    for s in range(0, n_layers, block):
        b = f"{s}-{min(s + block, n_layers) - 1}"
        lines.append(f"    layers {b:6s}            " + "  ".join(
            f"{by[f'reverse_block_{b}_{p}']['reproduced']:.3f}/{by[f'reverse_block_{b}_{p}']['kept_lost']:.2f}"
            for p in ("attn", "mlp", "both")))
    rev = sorted((r for r in rows if r["label"].startswith("reverse_layer_")), key=lambda r: -r["reproduced"])
    lines.append("  M4 top single-layer reverses: " + ", ".join(
        f"{r['label'][14:-5]} {r['reproduced']:.3f}" for r in rev[:8]))
    return "\n".join(lines)


@torch.no_grad()
def c4_loss(model, docs, dev, batch_size=8):
    """Mean next-token negative log-likelihood over held-out C4 documents (docs: (n, seqlen) ids)."""
    tot, n = 0.0, 0
    for i in range(0, len(docs), batch_size):
        ids = docs[i:i + batch_size].to(dev)
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1].float()
        nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1),
                                                reduction="sum")
        tot += nll.item()
        n += ids[:, 1:].numel()
    return tot / n


def run_lm_sweep(dense, pruned, tokenizer, facts, grp, docs, dev, cfgs, log=print):
    """C4 control for the M3/M4 sweep: per config, C4 loss and the mean target NLL on forgotten and kept
    facts, so fact damage and generic-text damage are measured on the same continuous scale.

    Normalize afterwards with lm_fractions(): for restore configs, the share of the pruned-vs-dense gap
    closed; for reverse configs, the share of it reproduced.
    """
    import time

    from lib.recall_sets import final_ranks

    restore, reverse = WeightMixer(target=pruned, source=dense), WeightMixer(target=dense, source=pruned)
    fg, kp = grp["forgotten"], grp["kept"]

    def score(model):
        _, p = final_ranks(model, tokenizer, facts, dev)
        nll = -np.log(np.clip(p, 1e-12, None))
        return {"c4_loss": c4_loss(model, docs, dev), "fact_nll_forgotten": float(nll[fg].mean()),
                "fact_nll_kept": float(nll[kp].mean())}

    rows = [dict(label="base_dense", direction="base", **score(dense)),
            dict(label="base_pruned", direction="base", **score(pruned))]
    t0 = time.time()
    for i, (label, direction, names) in enumerate(cfgs):
        mixer = restore if direction == "restore" else reverse
        with mixer.mixed(names):
            rows.append(dict(label=label, direction=direction, **score(mixer.target)))
        if i % 20 == 0:
            log(f"  [{i + 1}/{len(cfgs)}] {label}: c4 {rows[-1]['c4_loss']:.4f} ({time.time() - t0:.0f}s)")
    return rows


def lm_fractions(rows):
    """Add, per config, the share of the dense-to-pruned gap closed (restore) or reproduced (reverse)."""
    by = {r["label"]: r for r in rows}
    d, p = by["base_dense"], by["base_pruned"]
    out = []
    for r in rows:
        r = dict(r)
        for k in ("c4_loss", "fact_nll_forgotten", "fact_nll_kept"):
            gap = p[k] - d[k]
            if r["direction"] == "restore":
                r[f"{k}_closed"] = (p[k] - r[k]) / gap if gap else None
            elif r["direction"] == "reverse":
                r[f"{k}_reproduced"] = (r[k] - d[k]) / gap if gap else None
        out.append(r)
    return out
