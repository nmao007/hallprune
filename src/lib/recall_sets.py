"""Fact sets and metrics for the Step 1 interventions (layer restore, magnitude checks, rescaling).

Facts: the 4,000 CounterFact recall prompts used by the logit lens (lib/recall_lens.py), in the same
order, saved with their target token and a fit/test split to data/truth/recall_facts.jsonl
(scripts/build_recall_sets.py). The split is by SUBJECT, so a correction fitted on "fit" facts is
tested on entities it never saw.

Groups, for each pruned model, from the dense and pruned models' final-layer ranks:
  forgotten  the dense model recalls the fact (target is its top prediction), the pruned model doesn't
  kept       both recall it (used to check that an intervention doesn't break what still works)

Metrics for any intervened model, from its final-layer target ranks and probabilities:
  recovery          share of forgotten facts recalled again (top 1)
  forgotten_rank    median target rank on forgotten facts
  forgotten_prob    mean target probability on forgotten facts
  kept_retained     share of kept facts still recalled (collateral damage = 1 - this)
"""
import json
import random
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
RECALL_FILE = ROOT_DIR / "data" / "truth" / "recall_facts.jsonl"


def split_by_subject(facts, seed=0):
    """Assign each fact to "fit" or "test" by shuffling the unique subjects and halving them."""
    subjects = sorted({f["subject"] for f in facts})
    random.Random(seed).shuffle(subjects)
    fit = set(subjects[: len(subjects) // 2])
    for f in facts:
        f["split"] = "fit" if f["subject"] in fit else "test"
    return facts


def save_facts(facts, path=RECALL_FILE):
    with open(path, "w") as f:
        for x in facts:
            f.write(json.dumps(x) + "\n")


def load_facts(path=RECALL_FILE):
    with open(path) as f:
        return [json.loads(line) for line in f]


def groups(dense_final_rank, pruned_final_rank):
    d_ok, p_ok = dense_final_rank == 0, pruned_final_rank == 0
    return {"forgotten": d_ok & ~p_ok, "kept": d_ok & p_ok}


@torch.no_grad()
def final_ranks(model, tokenizer, facts, dev, batch_size=64):
    """Target rank (0 = top) and probability at the last prompt token, from the model's own output."""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ranks, probs = [], []
    for i in range(0, len(facts), batch_size):
        chunk = facts[i:i + batch_size]
        ids = [tokenizer(f["prompt"], add_special_tokens=True)["input_ids"] for f in chunk]
        L = max(len(x) for x in ids)
        batch = torch.full((len(ids), L), pad, dtype=torch.long)
        mask = torch.zeros((len(ids), L), dtype=torch.long)
        for j, x in enumerate(ids):
            batch[j, : len(x)] = torch.tensor(x)
            mask[j, : len(x)] = 1
        last = torch.tensor([len(x) - 1 for x in ids])
        h = model.model(input_ids=batch.to(dev), attention_mask=mask.to(dev)).last_hidden_state
        h = h[torch.arange(len(ids)), last.to(h.device)]
        logits = model.lm_head(h).float()
        t = torch.tensor([f["target"] for f in chunk], device=logits.device)
        tl = logits[torch.arange(len(ids)), t]
        ranks.append((logits > tl[:, None]).sum(-1).cpu())
        probs.append(torch.softmax(logits, -1)[torch.arange(len(ids)), t].cpu())
    return torch.cat(ranks).numpy().astype(np.int32), torch.cat(probs).numpy().astype(np.float32)


def metrics(rank, prob, grp, split=None, facts=None):
    """Recovery and collateral-damage metrics; restrict to one split with split="fit"/"test"."""
    sel = np.ones(len(rank), bool)
    if split is not None:
        sel = np.array([f["split"] == split for f in facts])
    fg, kp = grp["forgotten"] & sel, grp["kept"] & sel
    return {
        "n_forgotten": int(fg.sum()),
        "n_kept": int(kp.sum()),
        "recovery": float((rank[fg] == 0).mean()) if fg.any() else None,
        "forgotten_rank": float(np.median(rank[fg])) if fg.any() else None,
        "forgotten_prob": float(prob[fg].mean()) if fg.any() else None,
        "kept_retained": float((rank[kp] == 0).mean()) if kp.any() else None,
    }


def all_metrics(rank, prob, grp, facts):
    return {s: metrics(rank, prob, grp, None if s == "all" else s, facts) for s in ("all", "fit", "test")}
