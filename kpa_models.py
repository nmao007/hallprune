"""Knowledge-priced allocation on other models (Qwen3 1.7B / 8B / 14B), end to end, on Modal.

    modal run --detach kpa_models.py --model qwen3-1.7b --smoke     # tiny end-to-end check of the code
    modal run --detach kpa_models.py --model qwen3-8b               # full run
    modal run --detach kpa_models.py --model qwen3-8b --objective cf   # CounterFact-only fact objective

The recipe is the Llama-3.1-8B one and is the same for every model (RECIPE below; don't tune it per model):
  1. prep      the model's own 4,000-fact set (its tokenizer), the facts and QA train questions it knows
  2. baselines uniform and OWL Wanda at 50%; the one with lower perplexity is the reference, and its measured
               losses are the budget (OWL on Llama-3.1-8B, but OWL can be worse than uniform on other models)
  3. curves    damage curves around uniform, split over several GPUs
  4. rounds    LP -> prune from dense -> evaluate -> curves around the new model
  5. match     one more step with a tighter budget until WikiText-2 perplexity <= the reference's; that schedule is final
  6. bench     lm-eval on dense, uniform, OWL and the final schedule
Every finished step is a file on the volume, so rerunning the same command resumes. Results are copied to
results/<run>/ and data/schedules/<model>/. Summary table: python scripts/kpa_report.py <model>
"""
import subprocess
from pathlib import Path

import modal

REPO = "/root/hallprune"
# shards: GPUs per curve sweep. dtype: Qwen3 weights are bfloat16.
MODELS = {
    "qwen3-1.7b": dict(hf="Qwen/Qwen3-1.7B", dtype="bfloat16", shards=2),
    "qwen3-8b": dict(hf="Qwen/Qwen3-8B", dtype="bfloat16", shards=4),
    "qwen3-14b": dict(hf="Qwen/Qwen3-14B", dtype="bfloat16", shards=6),
}
RECIPE = dict(rounds=4, margins=(0, 4, 8, 12, 16, 20), uniform_offsets=(-0.2, 0.1, 0.2), n_facts=4000,
              n_trivia=2000, n_nq=4000, bench_limit=0)
SMOKE = dict(rounds=1, margins=(0,), uniform_offsets=(-0.1, 0.1), n_facts=600, n_trivia=150, n_nq=300, bench_limit=8)
BENCH = {  # tasks, shots, limit: same as runner.py BENCH_SUITE
    "zeroshot": ("boolq,rte,hellaswag,winogrande,arc_easy,arc_challenge,openbookqa,mmlu", 0, None),
    "nq_open": ("nq_open", 1, None),
    "triviaqa": ("triviaqa", 1, 5000),
}

image = (  # same as runner.py
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .pip_install("sentencepiece", "protobuf", "tiktoken", "pandas", "pyarrow", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache/hf"})
    .add_local_dir("src", f"{REPO}/src", ignore=["**/.DS_Store", "**/__pycache__", "out/**", "llm_weights/**"])
    .add_local_dir("data", f"{REPO}/data", ignore=["truth/raw/**", "**/.DS_Store"])
    .add_local_dir("tasks", f"{REPO}/tasks", ignore=["**/__pycache__"])
)
app = modal.App("hallprune-models", image=image)
hf_cache = modal.Volume.from_name("hallprune-hf-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("hallprune-out", create_if_missing=True)
# single_use_containers: no files stay open between calls, so fresh_volumes() can always reload
GPU = dict(gpu="H100", timeout=4 * 60 * 60, secrets=[modal.Secret.from_name("huggingface")],
           volumes={"/cache": hf_cache, "/out": out_vol}, single_use_containers=True)


def fresh_volumes():
    """First line of every GPU step: Modal may start the container before the previous step's commit."""
    hf_cache.reload()
    out_vol.reload()


def run_name(short, stem=""):
    return f"wanda-{stem + '-' if stem else ''}pd0.01-{short}"


def prep_file(short):
    return Path("/out/results", short, "prep.json")


def eval_file(short, stem):
    return Path("/out/results", run_name(short, stem), "diagnostics", "schedule_eval.json")


def curve_file(short, stem):
    return Path("/out/results", run_name(short, stem), "diagnostics", "damage_curves.json")


def schedule_file(short, stem):
    return Path("/out/results/schedules", short, f"{stem}.json")


def write_json(path, obj):
    """Write then rename, so an interrupted step never leaves a half-written file that looks finished."""
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)
    out_vol.commit()


class Bench:
    """Tokenizer, evaluation text and scoring functions shared by the GPU steps."""

    def __init__(self, cfg):
        import sys

        import torch
        from transformers import AutoTokenizer

        sys.path.append(f"{REPO}/src")
        from lib.data import get_loaders
        from lib.layer_outputs import c4_validation_batches

        self.cfg, self.dev, self.dtype = cfg, torch.device("cuda:0"), getattr(torch, cfg["dtype"])
        self.tok = AutoTokenizer.from_pretrained(cfg["hf"])
        self.c4 = c4_validation_batches(self.tok, n_docs=64, seqlen=256)
        self.wiki = torch.cat([x for x, _ in get_loaders("wikitext2", nsamples=32, seed=1, seqlen=1024,
                                                         tokenizer=self.tok)[0]])

    def load(self, path):
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=self.dtype).to(self.dev).eval()
        model.seqlen = 2048
        return model

    def lm_losses(self, model):
        from lib.weight_mix import c4_loss
        return {"c4_loss": c4_loss(model, self.c4, self.dev), "wiki_loss": c4_loss(model, self.wiki, self.dev, batch_size=4)}


@app.function(**GPU)
def prep(short: str, cfg: dict, recipe: dict) -> None:
    """Facts and QA questions the dense model knows, its scores, and its attention and MLP sizes."""
    fresh_volumes()
    import numpy as np

    b = Bench(cfg)
    from lib.allocate import group_sizes
    from lib.eval import eval_ppl
    from lib.qa_sets import dense_known, load_items
    from lib.recall_lens import load_recall_facts
    from lib.recall_sets import final_ranks, split_by_subject
    from lib.weight_mix import PARTS

    facts = split_by_subject(load_recall_facts(b.tok, n=recipe["n_facts"]))
    model = b.load(cfg["hf"])
    hf_cache.commit()
    sizes = group_sizes(model.config)
    for part, v in sizes.items():  # the LP's size constraint must match the real weights
        real = {sum(layer.get_submodule(n).weight.numel() for n in PARTS[part]) / 1e6 for layer in model.model.layers}
        assert len(real) == 1 and abs(real.pop() - v) < 1e-6, f"{part} size from the config is wrong"
    ranks, probs = final_ranks(model, b.tok, facts, b.dev)
    idx = np.where(ranks == 0)[0]
    items = dense_known(model, b.tok, load_items("triviaqa", recipe["n_trivia"], seed=0)
                        + load_items("nq_open", recipe["n_nq"], seed=0), b.dev)
    n_qa = {t: sum(it["task"] == t for it in items) for t in ("triviaqa", "nq_open")}
    ppl = float(eval_ppl(None, model, b.tok, b.dev))
    res = {"hf": cfg["hf"], "n_layers": model.config.num_hidden_layers, "sizes": sizes, "facts": facts,
           "fact_idx": idx.tolist(), "dense_fact_nll": (-np.log(np.clip(probs[idx], 1e-12, None))).round(4).tolist(),
           "items": items, "dense": {"wikitext_ppl": ppl, **b.lm_losses(model)}}
    print(f"{short}: {res['n_layers']} layers, sizes {sizes}, knows {len(idx)} of {len(facts)} facts, QA {n_qa}, "
          f"dense {res['dense']}", flush=True)
    assert len(idx) and min(n_qa.values()), "the dense model knows no facts in one of the sources"
    write_json(prep_file(short), res)


@app.function(**GPU)
def prune_eval(short: str, cfg: dict, stem: str, schedule: str) -> None:
    """Wanda at 50% (schedule: uniform, owl, or file = schedule_file(short, stem)), then recall and losses."""
    fresh_volumes()
    import json

    import torch

    out_dir = Path("/out", run_name(short, stem))
    if not (out_dir / "PRUNED").exists():
        cmd = ["python", "src/main.py", "--model", cfg["hf"], "--dtype", cfg["dtype"], "--cache_dir", "/cache/hf/hub",
               "--prune_method", "wanda", "--sparsity_ratio", "0.5", "--sparsity_type", "unstructured",
               "--layer_schedule", schedule, "--save", str(out_dir), "--save_model", str(out_dir)]
        if schedule == "file":
            cmd += ["--schedule_file", str(schedule_file(short, stem))]
        subprocess.run(cmd, cwd=REPO, check=True)
        (out_dir / "PRUNED").write_text("ok")
        out_vol.commit()
    b = Bench(cfg)
    from lib.recall_sets import final_ranks

    facts = json.loads(prep_file(short).read_text())["facts"]
    model = b.load(str(out_dir))
    ranks, probs = final_ranks(model, b.tok, facts, b.dev)
    zeros = {p: [] for p in ("self_attn", "mlp")}
    for layer in model.model.layers:
        for p, v in zeros.items():
            ws = [m.weight for m in getattr(layer, p).modules() if isinstance(m, torch.nn.Linear)]
            v.append(sum((w == 0).sum().item() for w in ws) / sum(w.numel() for w in ws))
    log = (out_dir / "log_wanda.txt").read_text().splitlines()[-1].split("\t")
    write_json(eval_file(short, stem), {
        "name": out_dir.name, "ranks": ranks.tolist(), "probs": probs.tolist(), "sparsity": float(log[1]),
        "wikitext_ppl": float(log[2]), "attn_sparsity": zeros["self_attn"], "mlp_sparsity": zeros["mlp"],
        **b.lm_losses(model)})


@app.function(**GPU)
def sweep_shard(short: str, cfg: dict, stem: str, offsets: list, shard: list) -> list:
    """One shard of the damage curves around a pruned model: CounterFact, TriviaQA and NQ NLL, C4, WikiText."""
    fresh_volumes()
    import json

    b = Bench(cfg)
    from lib.damage_curves import input_norms, sweep
    from lib.data import get_loaders
    from lib.kpa_iterate import QA_TASKS
    from lib.qa_sets import answer_nll

    pre = json.loads(prep_file(short).read_text())
    n = pre["n_layers"]
    by = {t: [it for it in pre["items"] if it["task"] == t] for t in QA_TASKS}
    sf = schedule_file(short, stem)
    sc = json.loads(sf.read_text()) if stem else {"attn": [0.5] * n, "mlp": [0.5] * n}
    dense, pruned = b.load(cfg["hf"]), b.load(f"/out/{run_name(short, stem)}")
    calib, _ = get_loaders("c4", nsamples=128, seed=0, seqlen=2048, tokenizer=b.tok)

    def qa_scores(model):
        return {f"{t}_nll": [round(v, 4) for v in answer_nll(model, b.tok, [it["prompt"] for it in by[t]],
                                                              [it["answer"] for it in by[t]], b.dev)] for t in QA_TASKS}

    return sweep(pruned, dense, b.tok, [pre["facts"][i] for i in pre["fact_idx"]], b.c4, b.wiki, b.dev,
                 input_norms(pruned, calib, b.dev), base={"attn": sc["attn"], "mlp": sc["mlp"]}, offsets=tuple(offsets),
                 n_layers=n, extra_fn=qa_scores, shard=tuple(shard))


@app.function(**GPU)
def bench(short: str, cfg: dict, stem: str, suite: str, limit: int) -> None:
    """One lm-eval suite on the dense model (stem "dense") or a pruned one."""
    fresh_volumes()
    model = cfg["hf"] if stem == "dense" else f"/out/{run_name(short, stem)}"
    out = bench_dir(short, stem, suite)
    tasks, shots, cap = BENCH[suite]
    cmd = ["lm_eval", "--model", "hf", "--model_args", f"pretrained={model},dtype={cfg['dtype']}", "--tasks", tasks,
           "--num_fewshot", str(shots), "--device", "cuda:0", "--batch_size", "auto", "--output_path", str(out), "--seed", "0"]
    if limit or cap:
        cmd += ["--limit", str(limit or cap)]
    if suite != "zeroshot":
        cmd += ["--log_samples"]
    subprocess.run(cmd, cwd=REPO, check=True)
    (out / "DONE").write_text("ok")
    out_vol.commit()


def bench_dir(short, stem, suite):
    name = short if stem == "dense" else run_name(short, stem)
    return Path("/out/results", name, "bench_results", suite)


@app.function(cpu=2, memory=8192, timeout=24 * 60 * 60, volumes={"/out": out_vol})
def pipeline(short: str, cfg: dict, recipe: dict, tag: str, objective: str) -> dict:
    """Runs the steps in order and solves the LPs. Only this CPU container waits; GPUs run only while working."""
    import json
    import sys
    import time

    import numpy as np

    sys.path.append(f"{REPO}/src")
    from lib.damage_curves import merge_shards
    from lib.kpa_iterate import QA_TASKS, RADII, mixed_fact_fn, next_schedule, source_means

    t0 = time.time()
    say = lambda m: print(f"[{(time.time() - t0) / 60:.1f} min] {short}: {m}", flush=True)  # noqa: E731
    read = lambda p: json.loads(p.read_text())  # noqa: E731

    def sync(calls):
        for c in calls:
            c.get()
        out_vol.reload()

    if not prep_file(short).exists():
        sync([prep.spawn(short, cfg, recipe)])
    pre = read(prep_file(short))
    idx, n = np.array(pre["fact_idx"]), pre["n_layers"]
    fit = np.array([pre["facts"][i]["split"] == "fit" for i in idx])
    say(f"{n} layers; knows {len(idx)} facts ({fit.sum()} fit, {(~fit).sum()} test); dense {pre['dense']}")

    def evaluated(stem):
        r = read(eval_file(short, stem))
        ok = np.array(r["ranks"])[idx] == 0
        say(f"{stem or 'uniform'}: recall {ok.mean():.4f} (test subjects {ok[~fit].mean():.4f})  C4 {r['c4_loss']:.4f}  "
            f"wiki-train {r['wiki_loss']:.4f}  ppl {r['wikitext_ppl']:.3f}  sparsity {r['sparsity']:.4f}")
        assert abs(r["sparsity"] - 0.5) < 0.005, "overall sparsity is off target"
        return r

    def curves_around(stem, offsets):
        f = curve_file(short, stem)
        if not f.exists():
            k = cfg["shards"]
            calls = [sweep_shard.spawn(short, cfg, stem, list(offsets), [i, k]) for i in range(k)]
            rows = merge_shards([c.get() for c in calls])
            assert len(rows) == 1 + 2 * n * len(offsets), "some sweep settings are missing"
            write_json(f, {"fact_idx": pre["fact_idx"], "rows": rows})
        return read(f)

    # baselines, and the curves around uniform as soon as uniform exists
    base = {"": "uniform", "owl": "owl"}
    calls = {s: prune_eval.spawn(short, cfg, s, sched) for s, sched in base.items() if not eval_file(short, s).exists()}
    if "" in calls:
        sync([calls.pop("")])
    uni = evaluated("")
    sw = curves_around("", recipe["uniform_offsets"])
    sync(calls.values())
    owl = evaluated("owl")
    reference, ref = min((("owl", owl), ("", uni)), key=lambda x: x[1]["wikitext_ppl"])
    say(f"reference baseline: {reference or 'uniform'}")
    budget = {k: ref[k] for k in ("c4_loss", "wiki_loss")}
    stems = ["", "owl"]

    # each source's answer NLL as a share of its own uniform-to-dense gap (fixed over rounds)
    dense_nll = {"cf": float(np.mean(np.array(pre["dense_fact_nll"])[fit])),
                 **{t: float(np.mean([it["dense_nll"] for it in pre["items"] if it["task"] == t])) for t in QA_TASKS}}
    gap = {s: v - dense_nll[s] for s, v in source_means(sw["rows"][0], fit).items()}
    say(f"uniform-to-dense gap per source {gap}; loss budget {budget}")
    assert min(gap.values()) > 0, "pruning didn't hurt one of the fact sources"
    fact_fn = mixed_fact_fn(fit, gap) if objective == "mixed" else (lambda r: source_means(r, fit)["cf"] / gap["cf"])

    R, final, matched = recipe["rounds"], None, False
    steps = [(f"{tag}{k}", k, 0) for k in range(1, R + 1)] + [(f"{tag}{R}m{m}", R + 1, m) for m in recipe["margins"]]
    radius = lambda k: RADII[min(k, len(RADII)) - 1]  # noqa: E731
    for stem, k, mg in steps:
        sf = schedule_file(short, stem)
        if not sf.exists():
            attn, mlp, info = next_schedule(sw, None, {x: v - mg / 1000 for x, v in budget.items()}, radius(k),
                                            2.0 if k == 1 else 1.0, fact_fn=fact_fn, sizes=pre["sizes"])
            say(f"{stem} LP: {json.dumps(info)}")
            write_json(sf, {"model": cfg["hf"], "objective": objective, "base": "uniform" if k == 1 else f"{tag}{k - 1}",
                            "budget": budget, "margin": mg / 1000, "gap": gap, "sizes": pre["sizes"], **info,
                            "attn": attn, "mlp": mlp})
        if not eval_file(short, stem).exists():
            sync([prune_eval.spawn(short, cfg, stem, "file")])
        r = evaluated(stem)
        stems.append(stem)
        if k <= R:
            sw = curves_around(stem, (-radius(k + 1), radius(k + 1)))
        else:
            final, matched = stem, r["wikitext_ppl"] <= ref["wikitext_ppl"]
            if matched:
                break
    say(f"final {final}; perplexity at or below the reference's: {matched}")

    calls = {(s, t): bench.spawn(short, cfg, s, t, recipe["bench_limit"]) for s in ("dense", "", "owl", final) for t in BENCH
             if not (bench_dir(short, s, t) / "DONE").exists()}
    failed = []
    for key, c in calls.items():  # one failed benchmark doesn't lose the others
        try:
            c.get()
        except Exception as e:
            failed.append(key)
            say(f"benchmark {key} FAILED: {e!r}")
    out_vol.reload()
    files = {}
    for s in ("dense", "", "owl", final):
        for t in BENCH:
            d = bench_dir(short, s, t)
            files.update({str(p.relative_to("/out/results")): p.read_bytes() for p in d.rglob("*.json*")})
    files.update({str(eval_file(short, s).relative_to("/out/results")): eval_file(short, s).read_bytes() for s in stems})
    files[f"{short}/prep.json"] = prep_file(short).read_bytes()
    summary = {"model": cfg["hf"], "objective": objective, "recipe": recipe, "stems": stems, "reference": reference, "final": final,
               "perplexity_matched": matched, "failed_benchmarks": [list(k) for k in failed]}
    files[f"{short}/kpa_{tag}.json"] = json.dumps(summary, indent=1).encode()
    return {"files": files, "schedules": {s: schedule_file(short, s).read_text() for s in stems[2:]}, "summary": summary}


@app.local_entrypoint()
def main(model: str, objective: str = "mixed", smoke: bool = False):
    assert model in MODELS, f"--model must be one of {list(MODELS)}"
    assert objective in ("mixed", "cf"), "--objective must be mixed or cf"
    short, recipe = (f"{model}-smoke", SMOKE) if smoke else (model, RECIPE)
    tag = "kpaM" if objective == "mixed" else "kpaU"
    res = pipeline.remote(short, MODELS[model], recipe, tag, objective)
    for rel, data in res["files"].items():
        dest = Path("results") / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    for stem, text in res["schedules"].items():
        dest = Path("data/schedules") / short / f"{stem}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
    print(res["summary"])
    print(f"python scripts/kpa_report.py {short} --tag {tag}")
