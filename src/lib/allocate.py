"""Steps 2-4 of knowledge-priced allocation: fit per-group damage curves, then solve

    minimize   sum_g F_g(s_g)                      (fact NLL, fit-subject facts only)
    subject to sum_g C_g(s_g) <= C_target          (C4 loss)
               sum_g W_g(s_g) <= W_target          (WikiText loss)
               sum_g w_g s_g  =  0.5 * sum_g w_g   (same model size)
               lo <= s_g <= hi

Curves are piecewise linear through the measured sparsities (lib/damage_curves.py), with slopes made
non-decreasing (convex: each extra point of sparsity costs at least as much as the last, which the
sweep confirmed for perplexity and which removes noise for tiny fact effects). Convex piecewise-linear
curves turn the problem into a linear program over segment variables: s_g = lo + sum_k d_gk, where
the LP fills segments in order because later segments are never cheaper.

`over_factor` multiplies damage on segments above 50%: single-group curves measured around uniform
under-predicted the cost of over-pruning many groups at once by ~2x (interactions).
"""
import numpy as np
from scipy.optimize import linprog

SIZES = {"attn": 41.9, "mlp": 176.2}  # Llama-3.1-8B decoder linears per layer, millions of weights
KEYS = ("fact", "c4_loss", "wiki_loss")


def group_sizes(config):
    """SIZES for any Llama-style model (q/k/v/o and gate/up/down without bias), from its HF config."""
    h = config.hidden_size
    hd = getattr(config, "head_dim", None) or h // config.num_attention_heads
    attn = 2 * h * hd * config.num_attention_heads + 2 * h * hd * config.num_key_value_heads
    return {"attn": attn / 1e6, "mlp": 3 * h * config.intermediate_size / 1e6}


def sweep_layers(sweep):
    """Number of decoder layers covered by a damage sweep."""
    return 1 + max(r["layer"] for r in sweep["rows"][1:])


def _pav(slopes, weights):
    """Pool-adjacent-violators: the closest non-decreasing sequence (weighted least squares)."""
    blocks = [[s, w, 1] for s, w in zip(slopes, weights)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            s0, w0, n0 = blocks[i]
            s1, w1, n1 = blocks[i + 1]
            blocks[i] = [(s0 * w0 + s1 * w1) / (w0 + w1), w0 + w1, n0 + n1]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return [s for s, _, n in blocks for _ in range(n)]


def curves(sweep, fact_mask=None, n_layers=None, fact_fn=None):
    """{(layer, part): {"x": breakpoints, key: values at breakpoints (relative to uniform)}}.
    fact_fn: if given, the fact objective of a row (a float) instead of its mean fact NLL over fact_mask."""
    rows = sweep["rows"]
    n_layers = n_layers or sweep_layers(sweep)
    base = rows[0]
    if fact_fn is None:
        fm = np.ones(len(base["fact_nll"]), bool) if fact_mask is None else np.asarray(fact_mask)
        fact_fn = lambda r: float(np.mean(np.array(r["fact_nll"])[fm]))  # noqa: E731
    bf = fact_fn(base)
    by = {(r["layer"], r["part"], r["s"]): r for r in rows[1:]}
    bs = {"attn": base.get("base_attn", [0.5] * n_layers), "mlp": base.get("base_mlp", [0.5] * n_layers)}
    out = {}
    for l in range(n_layers):
        for p in ("attn", "mlp"):
            b0 = bs[p][l]
            levels = sorted({s for (ll, pp, s) in by if ll == l and pp == p} | {b0})
            c = {"x": levels, "base": b0}
            for k in KEYS:
                ys = []
                for s in levels:
                    if s == b0:
                        ys.append(0.0)
                    elif k == "fact":
                        ys.append(fact_fn(by[(l, p, s)]) - bf)
                    else:
                        ys.append(by[(l, p, s)][k] - base[k])
                c[k] = ys
            out[(l, p)] = c
    return out


def predict(cv, attn, mlp, over_factor=1.0):
    """Predicted change vs uniform (sum over groups) for a schedule, per key."""
    tot = dict.fromkeys(KEYS, 0.0)
    for (l, p), c in cv.items():
        s = (attn if p == "attn" else mlp)[l]
        for k in KEYS:
            v = float(np.interp(s, c["x"], c[k]))
            tot[k] += v * (over_factor if s > c.get("base", 0.5) else 1.0)
    return tot


def solve(cv, c4_target, wiki_target, lo=0.3, hi=0.7, over_factor=2.0, fixed=(), n_layers=None, radius=None,
          sizes=SIZES):
    """LP over segments. Returns (attn, mlp) sparsity lists. `fixed`: groups pinned at their base sparsity.
    radius: if set, each group stays within base +- radius (and within [lo, hi]).
    sizes: weights per attention and MLP group (default Llama-3.1-8B; group_sizes() for other models)."""
    n_layers = n_layers or 1 + max(l for l, _ in cv)
    groups = [(l, p) for l in range(n_layers) for p in ("attn", "mlp")]
    w = np.array([sizes[p] for _, p in groups])
    var_g, var_len, cost = [], [], {k: [] for k in KEYS}
    base_val = {k: 0.0 for k in KEYS}   # value at s = lo, summed
    bounds = {}
    for gi, g in enumerate(groups):
        c = cv[g]
        b0 = c.get("base", 0.5)
        glo, ghi = (lo, hi) if radius is None else (max(lo, b0 - radius), min(hi, b0 + radius))
        bounds[g] = (glo, ghi)
        xs = np.array(c["x"])
        # breakpoints inside [glo, ghi], plus glo and ghi themselves (values interpolated)
        xs_g = np.unique(np.concatenate([[glo, ghi], xs[(xs > glo) & (xs < ghi)]]))
        if g in fixed:
            continue
        lens = np.diff(xs_g)
        for k in KEYS:
            ys = np.interp(xs_g, xs, np.array(c[k]))
            sl = np.diff(ys) / lens
            sl = np.where(xs_g[1:] > b0 + 1e-9, sl * over_factor, sl)
            sl = _pav(list(sl), list(lens))
            base_val[k] += ys[0]
            cost[k].append(sl)
        for j, L in enumerate(lens):
            var_g.append(gi)
            var_len.append(L)
    nv = len(var_g)
    F = np.concatenate(cost["fact"])
    C4 = np.concatenate(cost["c4_loss"])
    WK = np.concatenate(cost["wiki_loss"])
    # size: sum_g w_g s_g = 0.5 sum w, with s_g = lo + sum d (fixed groups contribute 0.5)
    free = [gi for gi, g in enumerate(groups) if g not in fixed]
    b = {g: cv[g].get("base", 0.5) for g in groups}
    total = sum(w[gi] * b[g] for gi, g in enumerate(groups))  # keep the base model's size
    size_rhs = total - sum(w[gi] * bounds[groups[gi]][0] for gi in free) - sum(w[gi] * b[g] for gi, g in enumerate(groups) if g in fixed)
    A_eq = [np.array([w[var_g[j]] for j in range(nv)])]
    A_ub = [C4, WK]
    b_ub = [c4_target - base_val["c4_loss"], wiki_target - base_val["wiki_loss"]]
    res = linprog(F, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[size_rhs],
                  bounds=[(0, L) for L in var_len], method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    s = {g: b[g] for g in groups if g in fixed}
    for gi in free:
        s[groups[gi]] = bounds[groups[gi]][0]
    for j in range(nv):
        s[groups[var_g[j]]] += res.x[j]
    attn = [round(float(s[(l, "attn")]), 4) for l in range(n_layers)]
    mlp = [round(float(s[(l, "mlp")]), 4) for l in range(n_layers)]
    return attn, mlp
