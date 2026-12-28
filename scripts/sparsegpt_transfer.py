"""Do Wanda-fitted sparsity schedules transfer to SparseGPT? Runs on one machine, without Modal.

For each schedule in data/schedules/: prune the dense model with SparseGPT, then measure recall on the 4,000
CounterFact facts, held-out C4 loss and WikiText-2 test perplexity (the same functions and settings as
runner.py). The uniform SparseGPT numbers come from results already in the repo, so uniform needs no GPU.

    python scripts/sparsegpt_transfer.py --smoke              # tiny random model, works on a CPU
    python scripts/sparsegpt_transfer.py                      # OWL and kpaU4m12 on one GPU
    python scripts/sparsegpt_transfer.py --report             # print the table again

Safe to re-run: finished schedules are skipped, and a model that was pruned but not evaluated is loaded from
disk instead of pruned again.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")  # HF_TOKEN; must come before the Hugging Face imports

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lib.data import TokenizerWrapper, get_loaders
from lib.eval import eval_ppl_wikitext
from lib.layer_outputs import c4_validation_batches
from lib.prune import find_layers, prune_sparsegpt
from lib.recall_sets import final_ranks, load_facts
from lib.weight_mix import c4_loss

MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"
DENSE = ROOT / "results" / "Meta-Llama-3.1-8B-Instruct" / "diagnostics"
UNIFORM = ROOT / "results" / "sparsegpt-pd0.01-llama-3.1-8b" / "diagnostics"
UNIFORM_PPL = 10.4534  # pruning log of the uniform SparseGPT run
T0 = time.time()


def say(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def write_json(path, obj):
    """Write then rename, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def load_schedule(stem):
    s = json.loads((ROOT / "data" / "schedules" / f"{stem}.json").read_text())
    return {"attn": [float(x) for x in s["attn"]], "mlp": [float(x) for x in s["mlp"]]}


def group_sparsity(model):
    """Measured sparsity of each attention / MLP block, and of all pruned weights together."""
    out, zeros, total = {"attn": [], "mlp": []}, 0, 0
    for layer in model.model.layers:
        cnt = {"attn": [0, 0], "mlp": [0, 0]}
        for name, m in find_layers(layer).items():
            c = cnt["attn" if name.startswith("self_attn") else "mlp"]
            c[0] += int((m.weight == 0).sum())
            c[1] += m.weight.numel()
        for g, (z, n) in cnt.items():
            out[g].append(z / n)
            zeros, total = zeros + z, total + n
    return out, zeros / total


def make_tiny_model(path):
    """Random 32-layer Llama with the real tokenizer: exercises the code, its scores mean nothing."""
    from transformers import LlamaConfig, LlamaForCausalLM
    if (path / "config.json").exists():
        return str(path)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=32,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    LlamaForCausalLM(cfg).half().save_pretrained(path)
    tok.save_pretrained(path)
    return str(path)


def load_model(path, dev):
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    model = model.to(dev).eval()
    model.seqlen = CFG.seqlen
    if CFG.smoke:  # a random model's flat fp16 logits overflow the CPU softmax over 128k tokens; real ones are peaked
        model.lm_head.register_forward_hook(lambda m, i, o: o.float())
    return model


def prune(stem, tokenizer, dev):
    np.random.seed(0)
    torch.random.manual_seed(0)
    model = load_model(CFG.model, dev)
    sched = load_schedule(stem)
    n = len(model.model.layers)
    assert len(sched["attn"]) == len(sched["mlp"]) == n, f"{stem} has {len(sched['attn'])} layers, model has {n}"
    with torch.no_grad():
        prune_sparsegpt(SimpleNamespace(nsamples=CFG.nsamples, seed=0, percdamp=0.01, sparsity_ratio=0.5,
                                        matrix_ratios=sched, layer_ratios=None), model, tokenizer, dev)
    got, total = group_sparsity(model)
    worst = max(abs(a - b) for g in got for a, b in zip(got[g], sched[g]))
    say(f"{stem}: pruned, overall sparsity {total:.4f}, largest gap to the schedule {worst:.4f}")
    assert worst < CFG.tol, "pruned model does not match its schedule"
    return model


def evaluate(model, tokenizer, dev):
    facts = load_facts()[:CFG.n_facts]
    ranks, probs = final_ranks(model, tokenizer, facts, dev)
    say(f"recall done, {int((ranks == 0).sum())} of {len(facts)} facts on top")
    c4 = c4_loss(model, c4_validation_batches(tokenizer, n_docs=CFG.c4_docs, seqlen=256), dev)
    _, enc = get_loaders("wikitext2", seed=0, seqlen=model.seqlen, tokenizer=tokenizer)
    ids = enc.input_ids if CFG.ppl_windows is None else enc.input_ids[:, :CFG.ppl_windows * model.seqlen]
    with torch.no_grad():
        ppl = eval_ppl_wikitext(model, TokenizerWrapper(ids), 1, dev)
    say(f"C4 loss {c4:.4f}, WikiText-2 perplexity {ppl:.4f}")
    bad = [k for k, v in {"c4": c4, "ppl": ppl, "probs": float(probs.sum())}.items() if not np.isfinite(v)]
    assert not bad, f"non-finite results: {bad}"
    got, total = group_sparsity(model)
    return {"ranks": ranks.tolist(), "probs": [float(p) for p in probs], "c4_loss": c4, "wikitext_ppl": ppl,
            "sparsity": total, "group_sparsity": got, "smoke": CFG.smoke}


def run_name(stem):
    return f"sparsegpt-{stem}-pd0.01-llama-3.1-8b"


def result_file(stem):
    return CFG.results / run_name(stem) / "diagnostics" / "schedule_eval.json"


def run(stem, tokenizer, dev):
    if result_file(stem).exists():
        return say(f"{stem}: already done, skipping")
    weights = CFG.out / run_name(stem)
    t = time.time()
    if (weights / "COMPLETE").exists():
        say(f"{stem}: loading the pruned model saved earlier")
        model = load_model(weights, dev)
    else:
        say(f"{stem}: pruning")
        model = prune(stem, tokenizer, dev)
        if CFG.save_model:
            shutil.rmtree(weights, ignore_errors=True)  # leftovers of an interrupted save
            model.save_pretrained(weights)
            tokenizer.save_pretrained(weights)
            (weights / "COMPLETE").touch()
            say(f"{stem}: weights saved to {weights}")
    res = evaluate(model, tokenizer, dev)
    write_json(result_file(stem), {"name": run_name(stem), "schedule": load_schedule(stem), **res,
                                   "minutes": (time.time() - t) / 60, "torch": torch.__version__,
                                   "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"})
    del model
    torch.cuda.empty_cache()
    say(f"{stem}: finished in {(time.time() - t) / 60:.1f} min")


def report(stems):
    n = CFG.n_facts
    facts = load_facts()[:n]
    known = np.load(DENSE / "recall_lens_ranks.npy")[:n, -1] == 0
    uni = np.load(UNIFORM / "recall_lens_ranks.npy")[:n, -1] == 0
    test = np.array([f["split"] == "test" for f in facts])
    lost = known & ~uni
    base = {r["label"]: r for r in json.loads((UNIFORM / "layer_restore_c4.json").read_text())}
    ok = {"uniform": uni}
    rows = [["uniform", uni, base["base_pruned"]["c4_loss"], UNIFORM_PPL]]
    for s in stems:
        if result_file(s).exists():
            r = json.loads(result_file(s).read_text())
            ok[s] = np.array(r["ranks"]) == 0
            rows.append([s, ok[s], r["c4_loss"], r["wikitext_ppl"]])
    print(f"\nSparseGPT at 50%: {known.sum()} facts the dense model knows, {lost.sum()} forgotten by uniform"
          + ("   [SMOKE TEST: these scores mean nothing]" if CFG.smoke else ""))
    print(f"{'schedule':12s} {'recall':>7s} {'recovery':>9s} {'test subj':>9s} {'C4 loss':>8s} {'ppl':>9s}")
    for s, o, c4, ppl in rows:
        print(f"{s:12s} {o[known].mean():7.1%} {o[lost].mean():9.1%} {o[lost & test].mean():9.1%} {c4:8.4f} {ppl:9.3f}")
    if "owl" in ok:
        for s in stems:
            if s in ok and s != "owl":
                w, l = int((ok[s] & ~ok["owl"] & known).sum()), int((ok["owl"] & ~ok[s] & known).sum())
                print(f"{s} vs owl on dense-known facts: gains {w}, loses {l}, z {(w - l) / max(w + l, 1) ** .5:.1f}")


def main():
    global CFG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--schedules", default="owl,kpaU4m12", help="comma list of files in data/schedules/, in run order")
    ap.add_argument("--smoke", action="store_true", help="tiny random model and little data; any machine")
    ap.add_argument("--report", action="store_true", help="only print the table from saved results")
    ap.add_argument("--out", type=Path, default=Path.home() / "hallprune_out", help="pruned weights (about 16 GB each)")
    ap.add_argument("--no-save-model", dest="save_model", action="store_false")
    ap.add_argument("--max-hours", type=float, default=3.0, help="don't start another model after this long")
    CFG = ap.parse_args()
    stems = [s for s in CFG.schedules.split(",") if s]
    CFG.model, CFG.results = MODEL_ID, ROOT / "results"
    CFG.nsamples, CFG.seqlen, CFG.n_facts, CFG.c4_docs, CFG.ppl_windows, CFG.tol = 128, 2048, 4000, 64, None, 0.005
    if CFG.smoke:
        CFG.out = CFG.out / "smoke"
        CFG.results = CFG.out / "results"
        CFG.nsamples, CFG.seqlen, CFG.n_facts, CFG.c4_docs, CFG.ppl_windows, CFG.tol = 4, 256, 256, 4, 4, 0.03
    for s in stems:
        load_schedule(s)  # fail on a bad name before loading anything
    if CFG.report:
        return report(stems)
    if not torch.cuda.is_available() and not CFG.smoke:
        sys.exit("No GPU found. Use --smoke to test on a CPU.")
    if all(result_file(s).exists() for s in stems):
        say("every schedule is already done")
        return report(stems)
    if CFG.smoke:
        CFG.model = make_tiny_model(CFG.out / "tiny-llama")
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(CFG.model, use_fast=False)
    for s in stems:
        if time.time() - T0 > CFG.max_hours * 3600:
            say(f"over --max-hours {CFG.max_hours}, not starting {s}; run again to continue")
            break
        run(s, tokenizer, dev)
    report(stems)


if __name__ == "__main__":
    main()
