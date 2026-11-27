"""Per-layer sparsity schedules, all averaging to the same overall sparsity.

  uniform     every decoder layer at the target (plain Wanda / SparseGPT)
  owl         OWL (Yin et al. 2024, arXiv:2310.05175): a layer's density grows with its share of
              outlier Wanda scores (|W| * ||x|| > M * the layer's mean score), mapped linearly onto
              [target - lam, target + lam]. Scores use dense-model activations on the calibration set.
  alpha       AlphaPruning (Lu et al. 2024, arXiv:2410.10912): heavy-tail exponent alpha (Hill
              estimator, xmin at the median eigenvalue) of each weight matrix's ESD, averaged per block;
              higher alpha (less well trained) -> more sparsity, mapped onto [target*(1-eps), target*(1+eps)]
              and rescaled to the target. Weight-only, no data.
  early_step  layers 0..early_layers-1 at early_sparsity, the rest at whatever keeps the overall target
              (the simple "protect the early layers" schedule motivated by the layer-restore sweep)

Every decoder layer of Llama has the same parameter count, so a plain mean over layers is the
parameter-weighted mean.
"""
import numpy as np
import torch
import torch.nn as nn

from .layerwrapper import WrappedGPT

SCHEDULES = ("uniform", "owl", "alpha", "early_step")


def _linears(layer):
    return {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}


def uniform(n_layers, target):
    return [float(target)] * n_layers


def early_step(n_layers, target, early_layers=8, early_sparsity=0.35):
    rest = (n_layers * target - early_layers * early_sparsity) / (n_layers - early_layers)
    assert 0 <= rest < 1, rest
    return [float(early_sparsity)] * early_layers + [float(rest)] * (n_layers - early_layers)


@torch.no_grad()
def owl_outlier_ratios(model, calib, dev, M=5.0):
    """Percent of Wanda scores above M x the layer mean, per decoder layer (dense activations)."""
    layers = model.model.layers
    wrapped, hooks = {}, []
    for i, layer in enumerate(layers):
        for n, m in _linears(layer).items():
            w = wrapped[(i, n)] = WrappedGPT(m)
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

    ratios = []
    for i, layer in enumerate(layers):
        mods = _linears(layer)
        tot, n_el = 0.0, 0
        for n, m in mods.items():  # pass 1: the layer's mean score over all its linears
            s = m.weight.data.float().abs() * wrapped[(i, n)].scaler_row.sqrt().reshape(1, -1)
            tot += s.sum().item()
            n_el += s.numel()
        thr = M * tot / n_el
        count = 0
        for n, m in mods.items():  # pass 2: how many scores clear M x mean
            s = m.weight.data.float().abs() * wrapped[(i, n)].scaler_row.sqrt().reshape(1, -1)
            count += (s > thr).sum().item()
        ratios.append(100.0 * count / n_el)
    return np.array(ratios)


def owl_from_outliers(outlier_ratios, target, lam=0.08):
    r = np.asarray(outlier_ratios, dtype=np.float64)
    span = r.max() - r.min()
    density = (r - r.min()) / span * 2 * lam if span > 0 else np.zeros_like(r)
    density = density - density.mean() + (1 - target)
    return (1 - density).tolist()


@torch.no_grad()
def hill_alpha(weight, xmin_pos=2, eps=1e-5):
    """PL_Alpha_Hill of the ESD of W^T W, xmin at the median nonzero eigenvalue (AlphaPruning's default)."""
    eigs = torch.linalg.svdvals(weight.float()).square().sort().values
    eigs = eigs[eigs > eps]
    i = int(len(eigs) / xmin_pos)
    n = len(eigs) - i
    logs = eigs.log()
    return float(1 + n / (logs[i:].sum() - n * logs[i]))


@torch.no_grad()
def alpha_per_layer(model, dev):
    out = []
    for layer in model.model.layers:
        out.append(float(np.mean([hill_alpha(m.weight.data.to(dev)) for m in _linears(layer).values()])))
    return np.array(out)


def alpha_from_metrics(alphas, target, eps=0.3):
    a = np.asarray(alphas, dtype=np.float64)
    span = a.max() - a.min()
    r = (a - a.min()) / span * (2 * eps) + (1 - eps) if span > 0 else np.ones_like(a)
    return (r * target / r.mean()).tolist()  # rescale the relative ratios so the mean is the target


def compute(schedule, model, tokenizer, dev, target, nsamples=128, seed=0, owl_m=5.0, owl_lambda=0.08,
            alpha_eps=0.3, early_layers=8, early_sparsity=0.35):
    """Returns (per-layer sparsities, info dict with the raw per-layer metric)."""
    n = len(model.model.layers)
    if schedule == "uniform":
        return uniform(n, target), {}
    if schedule == "early_step":
        return early_step(n, target, early_layers, early_sparsity), {}
    if schedule == "owl":
        from .data import get_loaders
        calib, _ = get_loaders("c4", nsamples=nsamples, seed=seed, seqlen=model.seqlen, tokenizer=tokenizer)
        o = owl_outlier_ratios(model, calib, dev, owl_m)
        return owl_from_outliers(o, target, owl_lambda), {"outlier_ratio": o.tolist(), "M": owl_m, "lambda": owl_lambda}
    if schedule == "alpha":
        a = alpha_per_layer(model, dev)
        return alpha_from_metrics(a, target, alpha_eps), {"alpha_hill": a.tolist(), "eps": alpha_eps}
    raise ValueError(schedule)
