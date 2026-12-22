"""Summary of a kpa_models.py run: fact recall, perplexity, benchmarks and paired tests against the better baseline.

Usage: python scripts/kpa_report.py qwen3-8b [--tag kpaM]
"""
import argparse
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
NORM = ("hellaswag", "arc_easy", "arc_challenge", "openbookqa")
SEVEN = ("boolq", "rte", "winogrande") + NORM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tag", default="kpaM")
    a = ap.parse_args()
    S = json.loads((R / a.model / f"kpa_{a.tag}.json").read_text())
    pre = json.loads((R / a.model / "prep.json").read_text())
    known = np.zeros(len(pre["facts"]), bool)
    known[pre["fact_idx"]] = True
    test = np.array([f["split"] == "test" for f in pre["facts"]])
    d = lambda s: R / (a.model if s == "dense" else f"wanda-{s + '-' if s else ''}pd0.01-{a.model}")  # noqa: E731
    ev = {s: json.loads((d(s) / "diagnostics" / "schedule_eval.json").read_text()) for s in S["stems"]}
    ok = {s: np.array(e["ranks"]) == 0 for s, e in ev.items()}
    lost = known & ~ok[""]
    ref, rname = S["reference"], S["reference"] or "uniform"  # lower-perplexity baseline
    z = lambda w, l: (w - l) / max(w + l, 1) ** 0.5  # noqa: E731
    print(f"{S['model']}: knows {known.sum()} facts, uniform forgets {lost.sum()} ({(lost & test).sum()} test subjects); "
          f"dense perplexity {pre['dense']['wikitext_ppl']:.3f}")
    print(f"{'schedule':10s} recall  recovery  test   ppl     C4      vs {rname} won/lost (z)")
    for s, e in ev.items():
        w, l = (known & ok[s] & ~ok[ref]).sum(), (known & ~ok[s] & ok[ref]).sum()
        print(f"{s or 'uniform':10s} {ok[s][known].mean():.3f}   {ok[s][lost].mean():.3f}    {ok[s][lost & test].mean():.3f}  "
              f"{e['wikitext_ppl']:.3f}  {e['c4_loss']:.4f}  {w}/{l} ({z(w, l):.1f})" + ("  <- final" if s == S["final"] else ""))
    if not S["perplexity_matched"]:
        print("NOTE: the final schedule's perplexity is above the reference baseline's")

    models = ("dense", "", "owl", S["final"])
    newest = lambda s, t, pat: max((d(s) / "bench_results" / t).rglob(pat), key=lambda p: p.name, default=None)  # noqa: E731
    print(f"\n{'benchmark':12s}" + "".join(f"{s or 'uniform':>10s}" for s in models))
    zs = {}
    for s in models:
        f = newest(s, "zeroshot", "results_*.json")
        r = json.loads(f.read_text())["results"] if f else {}
        v = {t: 100 * r[t]["acc_norm,none" if t in NORM else "acc,none"] for t in SEVEN + ("mmlu",) if t in r}
        zs[s] = {"zero-shot 7": np.mean([v[t] for t in SEVEN]) if all(t in v for t in SEVEN) else np.nan,
                 "mmlu": v.get("mmlu", np.nan)}
    for t in ("zero-shot 7", "mmlu"):
        print(f"{t:12s}" + "".join(f"{zs[s][t]:10.2f}" for s in models))
    for t in ("triviaqa", "nq_open"):
        em = {}
        for s in models:
            f = newest(s, t, f"samples_{t}_*.jsonl")
            em[s] = {x["doc_id"]: int(x["exact_match"]) for x in map(json.loads, f.open())} if f else {}
        line = f"{t:12s}" + "".join(f"{100 * np.mean(list(em[s].values())) if em[s] else np.nan:10.2f}" for s in models)
        o, k = em[ref], em[S["final"]]
        if o and o.keys() == k.keys():
            w, l = sum(k[i] > o[i] for i in o), sum(k[i] < o[i] for i in o)
            line += f"   vs {rname} {w}/{l} (z {z(w, l):.1f})"
        print(line)


if __name__ == "__main__":
    main()
