"""Knowledge-priced allocation on another model, end to end on one GPU, without Modal.

    python scripts/kpa_local.py --model tiny --smoke            # tiny random model, works on a CPU
    python scripts/kpa_local.py --model qwen3-8b                # full run
    python scripts/kpa_local.py --model qwen3-8b --report       # print the table again

The recipe is the one that produced kpaU4m12 on Llama-3.1-8B (RECIPE; the same for every model, don't tune it):
  1. prep       the model's own 4,000-fact set and the facts it knows
  2. baselines  uniform and OWL Wanda at 50%. The one with lower perplexity is the reference and its measured
                losses are the budget (OWL on Llama; OWL can be worse than uniform on other models)
  3. curves     damage curves around uniform, CounterFact only
  4. rounds     LP -> prune from dense -> evaluate -> curves around the new model, four times
  5. match      one more step with a tighter budget until perplexity <= the reference's; that schedule is final
Then run the benchmark command it prints.

Safe to re-run: every finished step is a file, and curves are saved in SHARDS pieces, so an interrupted run
continues where it stopped. --max-hours stops cleanly before the machine's own time limit.
"""
import argparse
import gc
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

from lib.kpa_iterate import RADII, next_schedule
from lib.models import MODELS, run_name

TAG = "kpaU"
SHARDS = 8
RECIPE = dict(rounds=4, margins=(0, 4, 8, 12, 16, 20), uniform_offsets=(-0.2, 0.1, 0.2), n_facts=4000, nsamples=128,
              seqlen=2048, c4_docs=64, c4_len=256, wiki_windows=32, wiki_len=1024, ppl_windows=None, tol=0.005)
SMOKE = dict(rounds=2, margins=(0, 4), uniform_offsets=(-0.2, 0.1, 0.2), n_facts=300, nsamples=4, seqlen=256,
             c4_docs=4, c4_len=64, wiki_windows=2, wiki_len=128, ppl_windows=4, tol=0.03)
T0 = time.time()


class OutOfTime(Exception):
    pass


def say(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def check_time():
    if time.time() - T0 > CFG.max_hours * 3600:
        raise OutOfTime


def read(path):
    return json.loads(path.read_text())


def write_json(path, obj):
    """Write then rename, so an interrupted step never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def weights_dir(stem):
    return CFG.out / run_name("wanda", stem, CFG.short)


def diag(stem, name):
    return CFG.results / run_name("wanda", stem, CFG.short) / "diagnostics" / name


def schedule_file(stem):
    return CFG.schedules / CFG.short / f"{stem}.json"


def radius(k):
    return RADII[min(k, len(RADII)) - 1]


def lp_step(sweep, fit, budget, k, margin, sizes):
    """Schedule for round k from the curves around round k-1's model. Damage above the base sparsity counts
    twice in round 1 only, because single-group curves around uniform underestimate joint over-pruning."""
    return next_schedule(sweep, fit, {x: v - margin / 1000 for x, v in budget.items()}, radius(k),
                         2.0 if k == 1 else 1.0, sizes=sizes)


def make_tiny_model(path):
    """Random 4-layer Qwen3 with the real tokenizer: exercises the code, its scores mean nothing."""
    import torch
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    if not (path / "config.json").exists():
        torch.manual_seed(0)
        tok = AutoTokenizer.from_pretrained(MODELS["qwen3-8b"]["hf"])
        Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=192, num_hidden_layers=4,
                                     num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                     tie_word_embeddings=False)).to(torch.bfloat16).save_pretrained(path)
        tok.save_pretrained(path)
    return str(path)


class Lab:
    """Tokenizer, texts, and the one pruned model kept in memory between steps."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        from lib.data import get_loaders
        from lib.layer_outputs import c4_validation_batches
        self.torch, self.dev = torch, torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.dtype = getattr(torch, CFG.dtype)
        self.tok = AutoTokenizer.from_pretrained(CFG.hf)
        r = CFG.recipe
        self.c4 = c4_validation_batches(self.tok, n_docs=r["c4_docs"], seqlen=r["c4_len"])
        train, test = get_loaders("wikitext2", nsamples=r["wiki_windows"], seed=1, seqlen=r["wiki_len"], tokenizer=self.tok)
        self.wiki = torch.cat([x for x, _ in train])
        ids = test.input_ids
        self.wiki_test = ids if r["ppl_windows"] is None else ids[:, : r["ppl_windows"] * r["seqlen"]]
        self.stem = self.model = self._calib = None

    def calib(self):
        if self._calib is None:
            from lib.data import get_loaders
            self._calib, _ = get_loaders("c4", nsamples=CFG.recipe["nsamples"], seed=0, seqlen=CFG.recipe["seqlen"],
                                         tokenizer=self.tok)
        return self._calib

    def load(self, path):
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=self.dtype, low_cpu_mem_usage=True)
        model = model.to(self.dev).eval()
        model.seqlen = CFG.recipe["seqlen"]
        return model

    def for_scoring(self, model):
        """Compute logits in float32: bfloat16 logits are too coarse for the small loss changes in the curves.
        Call only after saving, since it replaces the output head."""
        old = model.lm_head
        head = self.torch.nn.Linear(old.in_features, old.out_features, bias=False, device="meta")
        head.weight = self.torch.nn.Parameter(old.weight.detach().float().clone(), requires_grad=False)
        head.register_forward_pre_hook(lambda m, a: (a[0].float(),))
        model.lm_head = head
        return model

    def free(self):
        self.stem = self.model = None
        gc.collect()
        self.torch.cuda.empty_cache()

    def group_sparsity(self, model):
        out, zeros, total = {"attn": [], "mlp": []}, 0, 0
        for layer in model.model.layers:
            for g, part in (("attn", layer.self_attn), ("mlp", layer.mlp)):
                ws = [m.weight for m in part.modules() if isinstance(m, self.torch.nn.Linear)]
                z, n = sum(int((w == 0).sum()) for w in ws), sum(w.numel() for w in ws)
                out[g].append(z / n)
                zeros, total = zeros + z, total + n
        return out, zeros / total

    def pruned(self, stem):
        """The pruned model for a schedule: from memory, from disk, or made now."""
        if self.stem == stem:
            return self.model
        self.free()
        w = weights_dir(stem)
        if (w / "COMPLETE").exists():
            say(f"{stem}: loading the pruned model")
            model = self.load(w)
        else:
            say(f"{stem}: pruning")
            model = self.prune(stem)
            shutil.rmtree(w, ignore_errors=True)  # leftovers of an interrupted save
            model.save_pretrained(w)
            self.tok.save_pretrained(w)
            (w / "COMPLETE").touch()
        self.stem, self.model = stem, self.for_scoring(model)
        return self.model

    def prune(self, stem):
        from lib.layer_schedule import compute
        from lib.prune import prune_wanda
        np.random.seed(0)
        self.torch.random.manual_seed(0)
        model, r = self.load(CFG.hf), CFG.recipe
        n = model.config.num_hidden_layers
        if stem == "owl" and not schedule_file(stem).exists():
            ratios, info = compute("owl", model, self.tok, self.dev, 0.5, nsamples=r["nsamples"], seed=0)
            write_json(schedule_file(stem), {"model": CFG.hf, "method": "OWL", **info, "attn": ratios, "mlp": ratios})
        s = {"attn": [0.5] * n, "mlp": [0.5] * n} if stem == "uniform" else read(schedule_file(stem))
        s = {g: s[g] for g in ("attn", "mlp")}
        assert len(s["attn"]) == len(s["mlp"]) == n
        with self.torch.no_grad():
            prune_wanda(SimpleNamespace(nsamples=r["nsamples"], seed=0, sparsity_ratio=0.5, use_variant=False,
                                        matrix_ratios=s, layer_ratios=None), model, self.tok, self.dev)
        got, total = self.group_sparsity(model)
        worst = max(abs(a - b) for g in s for a, b in zip(got[g], s[g]))
        say(f"{stem}: overall sparsity {total:.4f}, largest gap to the schedule {worst:.4f}")
        assert worst < r["tol"] and abs(total - 0.5) < r["tol"], "the pruned model does not match its schedule"
        return model

    def losses(self, model):
        from lib.data import TokenizerWrapper
        from lib.eval import eval_ppl_wikitext
        from lib.weight_mix import c4_loss
        with self.torch.no_grad():
            r = {"c4_loss": c4_loss(model, self.c4, self.dev), "wiki_loss": c4_loss(model, self.wiki, self.dev, batch_size=4),
                 "wikitext_ppl": eval_ppl_wikitext(model, TokenizerWrapper(self.wiki_test), 1, self.dev)}
        assert all(np.isfinite(v) for v in r.values()), f"non-finite losses {r}"
        return r


def prep(lab):
    f = CFG.results / CFG.short / "prep.json"
    if not f.exists():
        from lib.allocate import group_sizes
        from lib.recall_lens import load_recall_facts
        from lib.recall_sets import final_ranks, split_by_subject
        facts = split_by_subject(load_recall_facts(lab.tok, n=CFG.recipe["n_facts"]))
        model = lab.load(CFG.hf)
        sizes = group_sizes(model.config)
        for g, part in (("attn", "self_attn"), ("mlp", "mlp")):  # the LP's size constraint must match the real weights
            for layer in model.model.layers:
                real = sum(m.weight.numel() for m in getattr(layer, part).modules() if isinstance(m, lab.torch.nn.Linear))
                assert abs(real / 1e6 - sizes[g]) < 1e-6, f"{g} size from the config is wrong"
        model = lab.for_scoring(model)
        ranks, probs = final_ranks(model, lab.tok, facts, lab.dev)
        # a random model knows nothing, so the tiny test treats its 64 best-ranked facts as known
        idx = np.sort(np.argsort(ranks, kind="stable")[:64]) if CFG.tiny else np.where(ranks == 0)[0]
        assert len(idx) >= (5 if CFG.smoke else 100), f"the dense model knows only {len(idx)} facts"
        write_json(f, {"hf": CFG.hf, "n_layers": model.config.num_hidden_layers, "sizes": sizes, "facts": facts,
                       "fact_idx": idx.tolist(), "dense": {"recall_nll": float(-np.log(np.clip(probs[idx], 1e-12, None)).mean()),
                                                           **lab.losses(model)}})
        del model
        lab.free()
    p = read(f)
    say(f"{CFG.short}: {p['n_layers']} layers, knows {len(p['fact_idx'])} of {len(p['facts'])} facts, dense {p['dense']}")
    return p


def evaluated(lab, pre, stem):
    f = diag(stem, "schedule_eval.json")
    if not f.exists():
        check_time()
        from lib.recall_sets import final_ranks
        model = lab.pruned(stem)
        ranks, probs = final_ranks(model, lab.tok, pre["facts"], lab.dev)
        got, total = lab.group_sparsity(model)
        write_json(f, {"name": run_name("wanda", stem, CFG.short), "ranks": ranks.tolist(),
                       "probs": [float(x) for x in probs], "sparsity": total, "attn_sparsity": got["attn"],
                       "mlp_sparsity": got["mlp"], **lab.losses(model)})
    r = read(f)
    ok = np.array(r["ranks"])[pre["fact_idx"]] == 0
    say(f"{stem}: recall {ok.mean():.4f}  C4 {r['c4_loss']:.4f}  wiki-train {r['wiki_loss']:.4f}  ppl {r['wikitext_ppl']:.3f}")
    return r


def curves_around(lab, pre, stem, offsets):
    f = diag(stem, "damage_curves.json")
    if not f.exists():
        from lib.damage_curves import input_norms, merge_shards, sweep
        n = pre["n_layers"]
        s = {"attn": [0.5] * n, "mlp": [0.5] * n} if stem == "uniform" else read(schedule_file(stem))
        part = lambda i: diag(stem, f"curves_part{i}of{SHARDS}.json")  # noqa: E731
        todo = [i for i in range(SHARDS) if not part(i).exists()]
        dense = norms = None
        for i in todo:
            check_time()
            if dense is None:
                model = lab.pruned(stem)
                norms = input_norms(model, lab.calib(), lab.dev)
                dense = lab.load(CFG.hf)
            t = time.time()
            rows = sweep(model, dense, lab.tok, [pre["facts"][j] for j in pre["fact_idx"]], lab.c4, lab.wiki, lab.dev, norms,
                         n_layers=n, base={g: s[g] for g in ("attn", "mlp")}, offsets=tuple(offsets), shard=(i, SHARDS),
                         log=lambda m: None)
            write_json(part(i), rows)
            say(f"{stem}: curves {i + 1}/{SHARDS} ({len(rows)} settings, {(time.time() - t) / len(rows):.1f} s each)")
        rows = merge_shards([read(part(i)) for i in range(SHARDS)])
        assert len(rows) == 1 + 2 * n * len(offsets), "some curve settings are missing"
        write_json(f, {"fact_idx": pre["fact_idx"], "rows": rows})
        for i in range(SHARDS):
            part(i).unlink()
        dense = norms = model = None
        gc.collect()
        lab.torch.cuda.empty_cache()
    if stem != "uniform":  # later steps need only the curves; keep uniform for the benchmarks
        if lab.stem == stem:
            lab.free()
        shutil.rmtree(weights_dir(stem), ignore_errors=True)
    return read(f)


def pipeline():
    lab, R = Lab(), CFG.recipe
    pre = prep(lab)
    fit = np.array([pre["facts"][i]["split"] == "fit" for i in pre["fact_idx"]])
    owl = evaluated(lab, pre, "owl")
    uni = evaluated(lab, pre, "uniform")
    reference, ref = min((("owl", owl), ("uniform", uni)), key=lambda x: x[1]["wikitext_ppl"])
    budget = {k: ref[k] for k in ("c4_loss", "wiki_loss")}
    say(f"reference baseline {reference}, loss budget {budget}")
    sw = curves_around(lab, pre, "uniform", R["uniform_offsets"])
    stems, final, matched = ["uniform", "owl"], None, False
    last = f"{TAG}{R['rounds']}"
    steps = [(f"{TAG}{k}", k, 0) for k in range(1, R["rounds"] + 1)] + [(f"{last}m{m}", R["rounds"] + 1, m) for m in R["margins"]]
    for stem, k, margin in steps:
        if not schedule_file(stem).exists():
            attn, mlp, info = lp_step(sw, fit, budget, k, margin, pre["sizes"])
            write_json(schedule_file(stem), {
                "model": CFG.hf, "objective": "cf", "base": "uniform" if k == 1 else f"{TAG}{k - 1}", "reference": reference,
                "budget": budget, "margin": margin / 1000, "sizes": pre["sizes"], **info, "attn": attn, "mlp": mlp})
            say(f"{stem}: solved, moves {info['groups_moved']} groups, budget share {info['budget_share']:.2f}, "
                f"predicted fact NLL {info['predicted']['fact']:+.4f}")
        r = evaluated(lab, pre, stem)
        stems.append(stem)
        if k <= R["rounds"]:
            sw = curves_around(lab, pre, stem, (-radius(k + 1), radius(k + 1)))
        else:
            if final:
                shutil.rmtree(weights_dir(final), ignore_errors=True)  # an earlier margin that missed the target
            final, matched = stem, r["wikitext_ppl"] <= ref["wikitext_ppl"]
            if matched:
                break
    write_json(CFG.results / CFG.short / f"kpa_{TAG}.json", {
        "model": CFG.hf, "objective": "cf", "recipe": R, "stems": stems, "reference": reference, "final": final,
        "perplexity_matched": matched, "smoke": CFG.smoke})
    say(f"done: final schedule {final}, perplexity at or below {reference}'s: {matched}")


def report():
    f = CFG.results / CFG.short / f"kpa_{TAG}.json"
    if not f.exists():
        return print("not finished yet: no final schedule")
    S, pre = read(f), read(CFG.results / CFG.short / "prep.json")
    known, test = np.zeros(len(pre["facts"]), bool), np.array([x["split"] == "test" for x in pre["facts"]])
    known[pre["fact_idx"]] = True
    ev = {s: read(diag(s, "schedule_eval.json")) for s in S["stems"]}
    ok = {s: np.array(e["ranks"]) == 0 for s, e in ev.items()}
    lost, ref = known & ~ok["uniform"], S["reference"]
    mean = lambda x: float(x.mean()) if len(x) else float("nan")  # noqa: E731
    print(f"\n{S['model']}: knows {known.sum()} facts, uniform forgets {lost.sum()}; dense perplexity "
          f"{pre['dense']['wikitext_ppl']:.3f}" + ("   [SMOKE TEST: these scores mean nothing]" if CFG.smoke else ""))
    print(f"{'schedule':11s} {'recall':>7s} {'recovery':>9s} {'test subj':>9s} {'C4 loss':>8s} {'ppl':>9s}   vs {ref}: gained/lost (z)")
    for s, e in ev.items():
        w, l = int((known & ok[s] & ~ok[ref]).sum()), int((known & ~ok[s] & ok[ref]).sum())
        print(f"{s:11s} {mean(ok[s][known]):7.1%} {mean(ok[s][lost]):9.1%} {mean(ok[s][lost & test]):9.1%} {e['c4_loss']:8.4f} "
              f"{e['wikitext_ppl']:9.3f}   {w}/{l} ({(w - l) / max(w + l, 1) ** .5:.1f})" + ("  <- final" if s == S["final"] else ""))
    if not S["perplexity_matched"]:
        print(f"NOTE: the final schedule's perplexity is above {ref}'s")
    names = list(dict.fromkeys([ref, S["final"], "uniform", "owl", "dense"]))
    print(f"\nbenchmarks: python scripts/bench_local.py --method wanda --model {CFG.short} --ref {ref} "
          f"--schedules {','.join(names)}" + (" --smoke" if CFG.smoke else ""))


def main():
    global CFG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["tiny", *MODELS])
    ap.add_argument("--smoke", action="store_true", help="very little data; results stay out of the repo")
    ap.add_argument("--report", action="store_true", help="only print the table from saved results")
    ap.add_argument("--out", type=Path, default=Path.home() / "hallprune_out", help="pruned weights")
    ap.add_argument("--max-hours", type=float, default=1.8, help="stop cleanly after this long; run again to continue")
    CFG = ap.parse_args()
    CFG.short, CFG.tiny = CFG.model, CFG.model == "tiny"
    if CFG.tiny and not CFG.smoke:
        sys.exit("--model tiny is only for --smoke")
    if CFG.short == "llama-3.1-8b" and not CFG.smoke:
        sys.exit("Llama's results already exist; this script would mix with them")
    CFG.recipe, CFG.results, CFG.schedules = (SMOKE if CFG.smoke else RECIPE), ROOT / "results", ROOT / "data" / "schedules"
    if CFG.smoke:
        CFG.out = CFG.out / "smoke"
        CFG.results, CFG.schedules = CFG.out / "results", CFG.out / "schedules"
    if CFG.report:
        return report()
    import torch
    if not torch.cuda.is_available() and not CFG.smoke:
        sys.exit("No GPU found. Use --smoke to test on a CPU.")
    m = MODELS["qwen3-8b"] if CFG.tiny else MODELS[CFG.short]
    CFG.dtype, CFG.hf = m["dtype"], make_tiny_model(CFG.out / "tiny-qwen3") if CFG.tiny else m["hf"]
    try:
        pipeline()
    except OutOfTime:
        say(f"over --max-hours {CFG.max_hours}: stopped cleanly, run the same command to continue")
        sys.exit(3)
    report()


if __name__ == "__main__":
    main()
