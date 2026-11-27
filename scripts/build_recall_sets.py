"""Build the Step 1 recall fact set and the per-model forgotten/kept groups.

Writes:
  data/truth/recall_facts.jsonl                         the 4,000 logit-lens facts (same order) with
                                                        target token ids and a by-subject fit/test split
  results/<pruned model>/diagnostics/recall_groups.json forgotten/kept fact indices per split, from the
                                                        logit-lens final ranks already in results/

Usage: python scripts/build_recall_sets.py   (needs the Llama-3.1 tokenizer and the recall_lens results)
"""
import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lib.recall_lens import load_recall_facts  # noqa: E402
from lib.recall_sets import RECALL_FILE, groups, save_facts, split_by_subject  # noqa: E402

DENSE = "Meta-Llama-3.1-8B-Instruct"
PRUNED = ["sparsegpt-pd0.01-llama-3.1-8b", "wanda-pd0.01-llama-3.1-8b"]


def main():
    tok = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3.1-8B-Instruct")
    facts = split_by_subject(load_recall_facts(tok, n=4000))
    save_facts(facts)
    n_fit = sum(f["split"] == "fit" for f in facts)
    print(f"{len(facts)} facts -> {RECALL_FILE.relative_to(ROOT)} (fit {n_fit}, test {len(facts) - n_fit}, "
          f"{len({f['subject'] for f in facts})} subjects)")

    dense = np.load(ROOT / "results" / DENSE / "diagnostics" / "recall_lens_ranks.npy")[:, -1]
    assert len(dense) == len(facts)
    split = np.array([f["split"] for f in facts])
    for name in PRUNED:
        pruned = np.load(ROOT / "results" / name / "diagnostics" / "recall_lens_ranks.npy")[:, -1]
        g = groups(dense, pruned)
        out = {k: {s: np.where(v & (split == s))[0].tolist() for s in ("fit", "test")} for k, v in g.items()}
        (ROOT / "results" / name / "diagnostics" / "recall_groups.json").write_text(json.dumps(out))
        print(name, {k: {s: len(i) for s, i in v.items()} for k, v in out.items()})


if __name__ == "__main__":
    main()
