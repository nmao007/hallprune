"""Knowledge-priced allocation with a mixed-format fact objective (CounterFact + TriviaQA + NQ-open).

Round 2 (kpa2r10) priced fact damage on CounterFact sentence completions only. Here the fact objective
is the average over three sources of the mean answer-NLL change, each divided by that source's gap
between the base (OWL) model and the dense model, so each source counts as "share of its own pruning
gap" and none dominates by scale:

    F(row) = mean_src [ mean NLL_src(row) / (mean NLL_src(OWL) - mean NLL_src(dense)) ]

Inputs (both around OWL's Wanda model, same group offsets):
  results/wanda-owl-pd0.01-llama-3.1-8b/diagnostics/damage_curves.json     CounterFact, C4, WikiText-train
  results/wanda-owl-pd0.01-llama-3.1-8b/diagnostics/qa_damage_curves.json  TriviaQA + NQ-open train QA

Constraints as in round 2: C4 and WikiText-train loss no worse than OWL, each group within OWL +- radius,
last MLP pinned. Writes data/schedules/<name>.json.

Usage: python scripts/solve_mixed.py [--radius 0.1] [--name kpa3mix10]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lib.allocate import curves, predict, solve  # noqa: E402
from lib.recall_sets import load_facts  # noqa: E402

D = ROOT / "results" / "wanda-owl-pd0.01-llama-3.1-8b" / "diagnostics"
SOURCES = ("cf", "triviaqa", "nq_open")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radius", type=float, default=0.1)
    ap.add_argument("--name", default="kpa3mix10")
    ap.add_argument("--weights", default="1,1,1", help="weights of CounterFact, TriviaQA, NQ-open")
    args = ap.parse_args()

    cf = json.loads((D / "damage_curves.json").read_text())
    qa = json.loads((D / "qa_damage_curves.json").read_text())
    facts = load_facts(ROOT / "data" / "truth" / "recall_facts.jsonl")
    fm = np.array([facts[i]["split"] == "fit" for i in cf["fact_idx"]])

    # merge QA scores into the CounterFact/C4/wiki rows by (layer, part, level)
    key = lambda r: (r["layer"], r["part"], round(r["s"], 4))  # noqa: E731
    qby = {key(r): r for r in qa["rows"]}
    rows = []
    for r in cf["rows"]:
        q = qby[key(r)]
        rows.append({**r, "triviaqa_nll": q["triviaqa_nll"], "nq_open_nll": q["nq_open_nll"]})
    merged = {"rows": rows}

    dense = {"cf": float(np.mean(np.array(qa["dense_fact_nll"])[fm]))}
    for t in ("triviaqa", "nq_open"):
        dense[t] = float(np.mean([it["dense_nll"] for it in qa["items"] if it["task"] == t]))
    mean = {"cf": lambda r: float(np.mean(np.array(r["fact_nll"])[fm])),
            "triviaqa": lambda r: float(np.mean(r["triviaqa_nll"])),
            "nq_open": lambda r: float(np.mean(r["nq_open_nll"]))}
    base = rows[0]
    gap = {s: mean[s](base) - dense[s] for s in SOURCES}
    w = dict(zip(SOURCES, [float(x) for x in args.weights.split(",")]))
    wsum = sum(w.values())
    print("dense-to-OWL gap (mean answer NLL):", {s: round(g, 3) for s, g in gap.items()},
          "| QA items:", {t: sum(it["task"] == t for it in qa["items"]) for t in ("triviaqa", "nq_open")})

    def fact_fn(r):
        return sum(w[s] * mean[s](r) / gap[s] for s in SOURCES) / wsum

    cv = curves(merged, fact_fn=fact_fn)
    attn, mlp = solve(cv, 0.0, 0.0, over_factor=1.0, fixed={(31, "mlp")}, radius=args.radius)

    # compare with the CounterFact-only round-2 schedule under each source's own curves
    ref = json.loads((ROOT / "data" / "schedules" / "kpa2r10.json").read_text())
    print(f"\npredicted change vs OWL, in share of each source's gap (negative = better):")
    print(f"{'schedule':12s} " + " ".join(f"{s:>9s}" for s in SOURCES) + "   C4 x1000  wiki x1000")
    pred = {}
    for nm, (a, m) in (("kpa2r10", (ref["attn"], ref["mlp"])), (args.name, (attn, mlp))):
        vals = []
        for s in SOURCES:
            c = curves(merged, fact_fn=lambda r, s=s: mean[s](r) / gap[s])
            vals.append(predict(c, a, m)["fact"])
        p = predict(cv, a, m)
        pred[nm] = dict(zip(SOURCES, vals), c4_loss=p["c4_loss"], wiki_loss=p["wiki_loss"])
        print(f"{nm:12s} " + " ".join(f"{v:+9.3f}" for v in vals) +
              f"   {1000 * p['c4_loss']:+8.2f}  {1000 * p['wiki_loss']:+9.2f}")
    diff = np.abs(np.array(attn + mlp) - np.array(ref["attn"] + ref["mlp"]))
    print(f"\nmoved vs kpa2r10: {int((diff > 0.01).sum())} of 64 groups, max {diff.max():.2f}")
    print("attn: " + " ".join(f"{x:.2f}" for x in attn))
    print("mlp:  " + " ".join(f"{x:.2f}" for x in mlp))

    out = ROOT / "data" / "schedules" / f"{args.name}.json"
    out.write_text(json.dumps({
        "method": "knowledge-priced allocation, mixed formats: LP on convexified single-group damage curves "
                  "around OWL's Wanda model; fact objective = weighted mean over CounterFact (fit subjects), "
                  "TriviaQA train and NQ-open train of answer-NLL change / that source's OWL-to-dense gap; "
                  f"C4 and WikiText-train loss <= OWL, each group within OWL +- {args.radius}, MLP 31 pinned",
        "weights": w, "gap": gap, "predicted_vs_owl": pred[args.name], "base": "wanda-owl",
        "attn": attn, "mlp": mlp}, indent=1))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
