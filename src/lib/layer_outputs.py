"""M5: are a pruned model's attention and MLP outputs "quieter" than the dense model's?

At every decoder layer, compare the outputs of the attention block and the MLP block (what each adds
to the residual stream), and the residual stream itself, between a dense and a pruned model:

  end-to-end  each model runs on its own residual stream, so layer l's output also reflects damage
              upstream of l
  local       the pruned block is fed the DENSE model's input to that block, which isolates the damage
              done by pruning that block alone

For each, per item and layer: norm ratio ||pruned|| / ||dense||, cosine(pruned, dense), and relative
error ||pruned - dense|| / ||dense||.

Items: the last token of each recall prompt (data/truth/recall_facts.jsonl), where the answer is
built, and tokens of held-out C4 validation text (the pruning calibration came from C4 train). If
outputs are quieter on facts than on C4, pruning preserved generic text better than factual recall
(calibration blindness). If the norm drops but the direction holds, a rescaling can help (Step 2).
"""
import numpy as np
import torch

METRICS = ("ratio", "cos", "relerr")


def _cmp(p, d):
    """p, d: (n, dim) float32. Returns norm ratio, cosine and relative error per row."""
    dn, pn = d.norm(dim=-1), p.norm(dim=-1)
    return {"ratio": (pn / dn.clamp(min=1e-6)),
            "cos": (p * d).sum(-1) / (pn * dn).clamp(min=1e-6),
            "relerr": (p - d).norm(dim=-1) / dn.clamp(min=1e-6)}


@torch.no_grad()
def compare_batch(dense, pruned, input_ids, attention_mask, rows, cols):
    """Per-layer comparison at positions (rows[i], cols[i]). Returns {key: (n_items, n_layers) array},
    keys like "e2e_attn_ratio", "local_mlp_cos", "e2e_resid_relerr"."""
    D, P = dense.model.layers, pruned.model.layers
    n = len(D)
    rec = {k: [None] * n for k in ("d_attn", "d_mlp", "l_attn", "l_mlp", "p_attn", "p_mlp")}
    dev_rows = rows.to(input_ids.device)
    dev_cols = cols.to(input_ids.device)

    def pick(x):
        return x[dev_rows.to(x.device), dev_cols.to(x.device)].float()

    def attn_hook(l):
        def hook(module, args, kwargs, output):
            rec["d_attn"][l] = pick(output[0])
            rec["l_attn"][l] = pick(P[l].self_attn(*args, **kwargs)[0])  # pruned block, dense input
        return hook

    def mlp_hook(l):
        def hook(module, args, output):
            rec["d_mlp"][l] = pick(output)
            rec["l_mlp"][l] = pick(P[l].mlp(*args))
        return hook

    def p_hook(key, l, attn):
        def hook(module, args, output):
            rec[key][l] = pick(output[0] if attn else output)
        return hook

    hs = []
    for l in range(n):
        hs.append(D[l].self_attn.register_forward_hook(attn_hook(l), with_kwargs=True))
        hs.append(D[l].mlp.register_forward_hook(mlp_hook(l)))
        hs.append(P[l].self_attn.register_forward_hook(p_hook("p_attn", l, True)))
        hs.append(P[l].mlp.register_forward_hook(p_hook("p_mlp", l, False)))
    try:
        d_out = dense.model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        p_out = pruned.model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
    finally:
        for h in hs:
            h.remove()

    out = {}
    for name, (pk, dk) in {"e2e_attn": ("p_attn", "d_attn"), "e2e_mlp": ("p_mlp", "d_mlp"),
                           "local_attn": ("l_attn", "d_attn"), "local_mlp": ("l_mlp", "d_mlp")}.items():
        per_layer = [_cmp(rec[pk][l], rec[dk][l]) for l in range(n)]
        for m in METRICS:
            out[f"{name}_{m}"] = torch.stack([x[m] for x in per_layer], 1).cpu().numpy()
    # residual stream after each layer (hidden_states[l + 1]; the last one is post-norm in HF)
    per_layer = [_cmp(pick(p_out.hidden_states[l + 1]), pick(d_out.hidden_states[l + 1])) for l in range(n)]
    for m in METRICS:
        out[f"e2e_resid_{m}"] = torch.stack([x[m] for x in per_layer], 1).cpu().numpy()
    return out


def _cat(chunks):
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


@torch.no_grad()
def compare_facts(dense, pruned, tokenizer, facts, dev, batch_size=32):
    """One item per fact: the last token of its recall prompt."""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    chunks = []
    for i in range(0, len(facts), batch_size):
        ids = [tokenizer(f["prompt"], add_special_tokens=True)["input_ids"] for f in facts[i:i + batch_size]]
        L = max(len(x) for x in ids)
        batch = torch.full((len(ids), L), pad, dtype=torch.long)
        mask = torch.zeros((len(ids), L), dtype=torch.long)
        for j, x in enumerate(ids):
            batch[j, : len(x)] = torch.tensor(x)
            mask[j, : len(x)] = 1
        rows = torch.arange(len(ids))
        cols = torch.tensor([len(x) - 1 for x in ids])
        chunks.append(compare_batch(dense, pruned, batch.to(dev), mask.to(dev), rows, cols))
    return _cat(chunks)


def c4_validation_batches(tokenizer, n_docs=64, seqlen=256, seed=0):
    """Held-out C4 text: the first n_docs validation documents with at least seqlen tokens, truncated."""
    from datasets import load_dataset
    val = load_dataset("allenai/c4", "en", data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
                       split="validation", verification_mode="no_checks")
    docs = []
    for ex in val:
        ids = tokenizer(ex["text"], add_special_tokens=True)["input_ids"]
        if len(ids) >= seqlen:
            docs.append(ids[:seqlen])
        if len(docs) >= n_docs:
            break
    return torch.tensor(docs)


@torch.no_grad()
def compare_c4(dense, pruned, docs, dev, batch_size=8, stride=4):
    """Items: every `stride`-th token of each document (skipping the first 8 positions)."""
    chunks = []
    cols_1 = torch.arange(8, docs.shape[1], stride)
    for i in range(0, len(docs), batch_size):
        batch = docs[i:i + batch_size]
        B = batch.shape[0]
        rows = torch.arange(B).repeat_interleave(len(cols_1))
        cols = cols_1.repeat(B)
        chunks.append(compare_batch(dense, pruned, batch.to(dev), torch.ones_like(batch).to(dev), rows, cols))
    return _cat(chunks)


def summarize(arrays, rows=None):
    """Per-layer medians of every metric over the selected items."""
    sel = slice(None) if rows is None else rows
    return {k: np.median(v[sel], 0).round(4).tolist() for k, v in arrays.items()}


def headline(summ, layers=(4, 8, 12, 16, 20, 24, 28, 31)):
    """Rows: group x metric, columns: layers."""
    lines = ["  " + " " * 30 + " ".join(f"L{l:<5d}" for l in layers)]
    for g, s in summ.items():
        for key in ("e2e_attn_ratio", "e2e_mlp_ratio", "local_attn_ratio", "local_mlp_ratio",
                    "local_attn_cos", "local_mlp_cos", "e2e_resid_cos"):
            lines.append(f"  {g[:12]:12s} {key:17s} " + " ".join(f"{s[key][l]:.3f} " for l in layers))
    return "\n".join(lines)


def prompt_positions(fast_tokenizer, facts):
    """Every token position of each recall prompt (BOS skipped), with its role.

    Returns (fact_index, position, role) arrays; role 0 = subject token (not its last), 1 = last subject
    token (where early MLPs look the subject up), 2 = other prompt token, 3 = last prompt token (where the
    answer is read out). A last subject token that is also the prompt's last token gets role 3.
    Needs a fast tokenizer for the character offsets.
    """
    fi, pos, role = [], [], []
    for i, f in enumerate(facts):
        enc = fast_tokenizer(f["prompt"], add_special_tokens=True, return_offsets_mapping=True)
        s = f["prompt"].find(f["subject"])
        e = s + len(f["subject"])
        offs = enc["offset_mapping"]
        subj = [k for k, (a, b) in enumerate(offs) if b > a and a < e and b > s] if s >= 0 else []
        last = len(offs) - 1
        for k in range(1, len(offs)):
            r = 3 if k == last else 1 if subj and k == subj[-1] else 0 if k in subj else 2
            fi.append(i), pos.append(k), role.append(r)
    return np.array(fi), np.array(pos), np.array(role)


@torch.no_grad()
def compare_facts_positions(dense, pruned, tokenizer, facts, fi, pos, dev, batch_size=32):
    """compare_batch at the given (fact index, position) pairs; returns arrays aligned with fi/pos."""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    chunks = []
    for i in range(0, len(facts), batch_size):
        ids = [tokenizer(f["prompt"], add_special_tokens=True)["input_ids"] for f in facts[i:i + batch_size]]
        L = max(len(x) for x in ids)
        batch = torch.full((len(ids), L), pad, dtype=torch.long)
        mask = torch.zeros((len(ids), L), dtype=torch.long)
        for j, x in enumerate(ids):
            batch[j, : len(x)] = torch.tensor(x)
            mask[j, : len(x)] = 1
        sel = (fi >= i) & (fi < i + len(ids))
        rows, cols = torch.tensor(fi[sel] - i), torch.tensor(pos[sel])
        chunks.append(compare_batch(dense, pruned, batch.to(dev), mask.to(dev), rows, cols))
    return _cat(chunks)
