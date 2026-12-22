"""Knowledge-priced allocation iterated from uniform (no OWL starting point).

Each round solves the LP on damage curves measured around the previous round's own pruned model, with a
trust radius, then re-prunes from dense. The loss budget is absolute: every round must land on the same C4 and
WikiText-train loss, so the LP's target is (budget - loss measured on the current model) and prediction
errors made in one round are corrected in the next. Budget = OWL's measured losses, used only so the result
can be compared with OWL at matched perplexity; OWL's schedule is never used.
"""
import numpy as np

from .allocate import SIZES, curves, predict, solve, sweep_layers

RADII = (0.10, 0.10, 0.05, 0.05, 0.05)


QA_TASKS = ("triviaqa", "nq_open")


def source_means(row, fit):
    """Mean answer NLL of a sweep row per fact source (CounterFact on fit subjects only)."""
    return {"cf": float(np.mean(np.array(row["fact_nll"])[fit])),
            **{t: float(np.mean(row[f"{t}_nll"])) for t in QA_TASKS}}


def mixed_fact_fn(fit, gap):
    """Mixed-format fact objective: equal-weight mean over sources of answer NLL / that source's pruning gap."""
    return lambda row: float(np.mean([v / gap[s] for s, v in source_means(row, fit).items()]))


def merge_qa(sweep, qa_rows):
    """Add QA scores to CounterFact/C4/wiki rows measured at the same (layer, part, level)."""
    key = lambda r: (r["layer"], r["part"], round(r["s"], 4))  # noqa: E731
    by = {key(r): r for r in qa_rows}
    return {**sweep, "rows": [{**r, **{f"{t}_nll": by[key(r)][f"{t}_nll"] for t in QA_TASKS}} for r in sweep["rows"]]}


def next_schedule(sweep, fact_mask, budget, radius, over_factor, lo=0.3, hi=0.7, fact_fn=None,
                  sizes=SIZES):
    """One LP step around sweep's base model. budget: {"c4_loss", "wiki_loss"} absolute losses.
    If the budget can't be reached within the trust radius, aims for the largest feasible share of the
    correction. The last layer's MLP stays at its base sparsity. Returns (attn, mlp, info)."""
    n_layers = sweep_layers(sweep)
    base = sweep["rows"][0]
    cv = curves(sweep, fact_mask=fact_mask, fact_fn=fact_fn)
    need = {k: budget[k] - base[k] for k in ("c4_loss", "wiki_loss")}
    # share < 1 only relaxes constraints the current model violates (need < 0); slack is never taken away
    for share in np.linspace(1, 0, 21):
        t = {k: v * share if v < 0 else v for k, v in need.items()}
        try:
            attn, mlp = solve(cv, t["c4_loss"], t["wiki_loss"], lo=lo, hi=hi, over_factor=over_factor,
                              fixed={(n_layers - 1, "mlp")}, radius=radius, sizes=sizes)
            break
        except RuntimeError:
            continue
    else:
        raise RuntimeError("no feasible step inside the trust radius")
    b = np.array(base.get("base_attn", [0.5] * n_layers) + base.get("base_mlp", [0.5] * n_layers))  # uniform sweep has no base
    move = np.abs(np.array(attn + mlp) - b)
    info = {"radius": radius, "over_factor": over_factor, "budget_share": float(share), "needed": need,
            "predicted": predict(cv, attn, mlp, over_factor), "max_move": float(move.max()),
            "groups_moved": int((move > 0.01).sum())}
    return attn, mlp, info
