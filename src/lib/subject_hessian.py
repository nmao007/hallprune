"""SparseGPT with a subject-token term in the Hessian, for chosen layers only.

The local-damage check (lib/layer_outputs.prompt_positions) found that pruned layers 0-3 reconstruct
subject tokens ~15-20% worse than other tokens of the same prompts or of C4, in MLP and attention. The
plain SparseGPT objective weights errors by H = X X^T over C4 calibration tokens, where subject tokens are
rare. Here each pruned linear's Hessian gets a second term from its inputs at subject tokens:

    H = H_c4 + c * H_subj,   c chosen so that the subject term is a share `rho` of tr(H)

Damping stays relative to mean(diag(H_c4)), so rho = 0 is exactly plain SparseGPT.

Calibration subjects come from CounterFact quads whose subjects are NOT among the recall facts', so the
recall facts measure generalization to unseen entities.

Layers are pruned sequentially, as SparseGPT does: layer l's calibration inputs come from the model with
layers < l already pruned. Each layer's inputs are collected by running the model forward and stopping
right after layer l.
"""
import json
import random

import torch

from .prune import find_layers
from .sparsegpt import SparseGPT
from .truth_data import QUADS_FILE


class _Stop(Exception):
    pass


def subject_calibration(fast_tokenizer, exclude_subjects, n=2000, seed=0, path=QUADS_FILE, batch_size=64):
    """Batches (input_ids, attention_mask, subject_mask) of CounterFact prompts with unseen subjects."""
    seen, rows = set(exclude_subjects), []
    with open(path) as f:
        for line in f:
            q = json.loads(line)
            if q["subject"] in seen or q["prompt"].find(q["subject"]) < 0:
                continue
            seen.add(q["subject"])
            rows.append(q)
    random.Random(seed).shuffle(rows)
    rows = rows[:n]
    pad = fast_tokenizer.pad_token_id if fast_tokenizer.pad_token_id is not None else 0
    batches = []
    for i in range(0, len(rows), batch_size):
        encs, masks = [], []
        for q in rows[i:i + batch_size]:
            enc = fast_tokenizer(q["prompt"], add_special_tokens=True, return_offsets_mapping=True)
            s = q["prompt"].find(q["subject"])
            e = s + len(q["subject"])
            encs.append(enc["input_ids"])
            masks.append([b > a and a < e and b > s for a, b in enc["offset_mapping"]])
        L = max(len(x) for x in encs)
        ids = torch.full((len(encs), L), pad, dtype=torch.long)
        am = torch.zeros((len(encs), L), dtype=torch.long)
        sm = torch.zeros((len(encs), L), dtype=torch.bool)
        for j, (x, m) in enumerate(zip(encs, masks)):
            ids[j, :len(x)] = torch.tensor(x)
            am[j, :len(x)] = 1
            sm[j, :len(x)] = torch.tensor(m)
        batches.append((ids, am, sm))
    return batches, [q["subject"] for q in rows]


@torch.no_grad()
def prune_layers(model, c4_calib, subj_batches, dev, layers=range(8), sparsity=0.5, rho=0.0, percdamp=0.01,
                 log=print):
    """SparseGPT on `layers` only (in place); rho > 0 adds the subject term. Returns per-linear stats."""
    use_cache = model.config.use_cache
    model.config.use_cache = False
    stats = []
    try:
        for l in layers:
            layer = model.model.layers[l]
            subset = find_layers(layer)
            gpts = {n: SparseGPT(m) for n, m in subset.items()}
            hs = {n: torch.zeros_like(g.H) for n, g in gpts.items()} if rho > 0 else {}
            ns = {n: 0 for n in gpts}
            state = {"mask": None}

            def add(n):
                def hook(mod, inp, out):
                    x = inp[0].data
                    if state["mask"] is None:
                        gpts[n].add_batch(x, out.data)
                    else:
                        xs = x[state["mask"].to(x.device)].float()
                        hs[n] += xs.t() @ xs
                        ns[n] += xs.shape[0]
                return hook

            def stop(mod, inp, out):
                raise _Stop

            handles = [m.register_forward_hook(add(n)) for n, m in subset.items()]
            handles.append(layer.register_forward_hook(stop))
            try:
                for ids, _ in c4_calib:
                    try:
                        model(ids.to(dev))
                    except _Stop:
                        pass
                if rho > 0:
                    for ids, am, sm in subj_batches:
                        state["mask"] = sm
                        try:
                            model(input_ids=ids.to(dev), attention_mask=am.to(dev))
                        except _Stop:
                            pass
                    state["mask"] = None
            finally:
                for h in handles:
                    h.remove()

            for n, g in gpts.items():
                base = torch.mean(torch.diag(g.H))
                share = 0.0
                if rho > 0 and ns[n] > 0:
                    hsub = hs[n] * (2.0 / ns[n])
                    c = rho / (1 - rho) * torch.trace(g.H) / torch.trace(hsub)
                    g.H = g.H + c * hsub
                    share = float(torch.trace(c * hsub) / torch.trace(g.H))
                    del hsub
                g.fasterprune(sparsity, percdamp=percdamp, damp_base=base, blocksize=128)
                g.free()
                stats.append({"layer": l, "linear": n, "subject_tokens": ns[n], "subject_share": share})
            hs.clear()
            torch.cuda.empty_cache()
            log(f"  pruned layer {l} (rho {rho})")
    finally:
        model.config.use_cache = use_cache
    return stats
