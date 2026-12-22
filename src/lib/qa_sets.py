"""Closed-book QA items for fitting damage curves in a second format (TriviaQA, NQ-open TRAIN splits).

The recall benchmark scores single-token completions of CounterFact sentences. Knowledge-priced curves
fitted on it transferred to TriviaQA only partly (recovery 50% -> 10%). Here the curves also see
questions with free-text, often multi-token answers, in exactly the prompt format lm-eval 0.4.13 uses
for `triviaqa` and `nq_open` (1-shot, no BOS), but drawn from the TRAIN splits, so the reported
validation-split scores stay held out.

Items the dense model answers correctly (greedy, lm-eval's stop strings and exact-match rules) are kept;
the curve objective for each is the NLL of the dense model's own correct answer string, teacher-forced
after the prompt (summed over answer tokens).
"""
import random
import re
import string

import torch

TASKS = {
    "triviaqa": dict(path="mandarjoshi/trivia_qa", name="rc.nocontext", desc="", shot_sep="\n\n",
                     fmt=lambda q: f"Question: {q}?\nAnswer:", articles=False),
    "nq_open": dict(path="google-research-datasets/nq_open", name=None, desc="Answer these questions:\n\n",
                    shot_sep="\n", fmt=lambda q: f"Q: {q}?\nA:", articles=True),
}
STOPS = ("\n", ".", ",")
_ARTICLES = re.compile(r"\b(?:The |the |An |A |The |a |an )")
_PUNCT = str.maketrans("", "", string.punctuation)


def _aliases(task, doc):
    return list(doc["answer"]["aliases"]) if task == "triviaqa" else list(doc["answer"])


def load_items(task, n, seed=0):
    """n train questions as {task, question, aliases, prompt}, each prompt with one other train item as its shot."""
    from datasets import load_dataset

    cfg = TASKS[task]
    ds = load_dataset(cfg["path"], cfg["name"], split="train")
    rng = random.Random(seed)
    idx = rng.sample(range(len(ds)), 2 * n)
    items = []
    for i, j in zip(idx[:n], idx[n:]):
        d, s = ds[i], ds[j]
        shot = cfg["fmt"](s["question"]) + " " + _aliases(task, s)[0]
        items.append({"task": task, "question": d["question"], "aliases": _aliases(task, d),
                      "prompt": cfg["desc"] + shot + cfg["shot_sep"] + cfg["fmt"](d["question"])})
    return items


def exact_match(pred, aliases, task):
    """lm-eval exact_match: regexes (NQ articles), then case, then punctuation; equality with any alias."""
    def norm(s):
        if TASKS[task]["articles"]:
            s = _ARTICLES.sub("", s)
        return s.lower().translate(_PUNCT).strip()
    p = norm(pred)
    return any(p == norm(a) for a in aliases)


@torch.no_grad()
def generate(model, tokenizer, prompts, dev, max_new_tokens=24, batch_size=64):
    """Greedy answers, cut at lm-eval's stop strings, leading whitespace removed."""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    outs = []
    for i in range(0, len(prompts), batch_size):
        ids = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts[i:i + batch_size]]
        L = max(len(x) for x in ids)
        batch = torch.full((len(ids), L), pad, dtype=torch.long)
        mask = torch.zeros((len(ids), L), dtype=torch.long)
        for j, x in enumerate(ids):  # left padding
            batch[j, L - len(x):] = torch.tensor(x)
            mask[j, L - len(x):] = 1
        gen = model.generate(input_ids=batch.to(dev), attention_mask=mask.to(dev), max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=pad)
        for g in gen[:, L:]:
            text = tokenizer.decode(g, skip_special_tokens=True)
            cut = min([text.find(s) for s in STOPS if s in text] or [len(text)])
            outs.append(text[:cut].lstrip())
    return outs


@torch.no_grad()
def answer_nll(model, tokenizer, prompts, answers, dev, batch_size=64):
    """Summed NLL of " " + answer after each prompt (prompt and answer tokenized separately, as lm-eval does)."""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ps = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts]
    as_ = [tokenizer(" " + a, add_special_tokens=False)["input_ids"] for a in answers]
    order = sorted(range(len(ps)), key=lambda k: len(ps[k]) + len(as_[k]))  # less padding
    out = [0.0] * len(ps)
    for i in range(0, len(order), batch_size):
        ks = order[i:i + batch_size]
        seqs = [ps[k] + as_[k] for k in ks]
        L = max(len(s) for s in seqs)
        batch = torch.full((len(seqs), L), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs):
            batch[j, :len(s)] = torch.tensor(s)
            mask[j, :len(s)] = 1
        h = model.model(input_ids=batch.to(dev), attention_mask=mask.to(dev)).last_hidden_state
        # logits only where an answer token is predicted
        rows, cols, tgts, owner = [], [], [], []
        for j, k in enumerate(ks):
            n_p, n_a = len(ps[k]), len(as_[k])
            rows += [j] * n_a
            cols += list(range(n_p - 1, n_p + n_a - 1))
            tgts += as_[k]
            owner += [j] * n_a
        hs = h[torch.tensor(rows, device=h.device), torch.tensor(cols, device=h.device)]
        logp = torch.log_softmax(model.lm_head(hs).float(), -1)
        tok_nll = -logp[torch.arange(len(tgts), device=logp.device), torch.tensor(tgts, device=logp.device)]
        per = torch.zeros(len(ks), device=logp.device).index_add_(0, torch.tensor(owner, device=logp.device), tok_nll)
        for j, k in enumerate(ks):
            out[k] = float(per[j])
    return out


def dense_known(model, tokenizer, items, dev):
    """Keep items the dense model answers correctly; attach its answer string and that answer's dense NLL."""
    preds = generate(model, tokenizer, [it["prompt"] for it in items], dev)
    kept = [dict(it, answer=p) for it, p in zip(items, preds) if p and exact_match(p, it["aliases"], it["task"])]
    nll = answer_nll(model, tokenizer, [it["prompt"] for it in kept], [it["answer"] for it in kept], dev)
    for it, v in zip(kept, nll):
        it["dense_nll"] = round(v, 4)
    return kept
