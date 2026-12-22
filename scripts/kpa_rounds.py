"""Per-round table for the from-uniform iteration (runner.py::kpa_iterate_spawn), next to earlier schedules.

Usage: python scripts/kpa_rounds.py [extra schedule names ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
from lib.recall_sets import load_facts  # noqa: E402

run = lambda t: f"wanda-{t}-pd0.01-llama-3.1-8b"  # noqa: E731
dense = np.load(R / "Meta-Llama-3.1-8B-Instruct/diagnostics/recall_lens_ranks.npy")[:, -1] == 0
uni = np.load(R / "wanda-pd0.01-llama-3.1-8b/diagnostics/recall_lens_ranks.npy")[:, -1] == 0
test = np.array([f["split"] == "test" for f in load_facts(ROOT / "data/truth/recall_facts.jsonl")])
old = {r["name"]: r for r in json.loads((R / "layer_schedules.json").read_text())}
forgot = dense & ~uni


def load(t):
    p = R / run(t) / "diagnostics" / "schedule_eval.json"
    if p.exists():
        e = json.loads(p.read_text())
        return np.array(e["ranks"]) == 0, e["c4_loss"], e["wikitext_ppl"]
    o = old[run(t)]
    return np.load(p.parent / "recall_final_ranks.npy") == 0, o["c4_loss"], o["wikitext_ppl"]


def main():
    names = ["owl", "kpa2r10", "kpa2r15"] + [f"kpaU{k}" for k in range(1, 6)] + sys.argv[1:]
    owl = load("owl")[0]
    print(f"dense-known {dense.sum()}, forgotten by uniform {forgot.sum()} ({(forgot & test).sum()} test subjects)")
    print(f"{'schedule':10s} recall  recov  recov-test  newly-lost  C4 loss  wiki ppl  vs OWL fixed/broken")
    for t in names:
        ok, c4, ppl = load(t)
        print(f"{t:10s} {ok[dense].mean():.3f}  {ok[forgot].mean():.3f}  {ok[forgot & test].mean():10.3f}  "
              f"{(dense & uni & ~ok).sum():10d}  {c4:.4f}  {ppl:8.3f}  {(dense & ok & ~owl).sum()}/{(dense & ~ok & owl).sum()}")
    S = {t: json.loads((ROOT / "data/schedules" / f"{t}.json").read_text()) for t in names if t != "owl"}
    v = {t: np.array(s["attn"] + s["mlp"]) for t, s in S.items()}
    seq = [f"kpaU{k}" for k in range(1, 6)]
    print("mean |move| between rounds:", [round(float(np.abs(v[b] - v[a]).mean()), 3) for a, b in zip(seq, seq[1:])])
    print("corr(kpaU5, kpa2r10) =", round(float(np.corrcoef(v["kpaU5"], v["kpa2r10"])[0, 1]), 3))
    for t in ("kpa2r10", "kpaU5"):
        for p in ("attn", "mlp"):
            print(f"{t:8s} {p:4s} " + " ".join(f"{x:.2f}" for x in S[t][p]))


if __name__ == "__main__":
    main()
