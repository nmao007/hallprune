"""Run HallPrune (or a baseline) on Llama 3.1 8B on a Modal H100.

    modal secret create huggingface HF_TOKEN=hf_...
    modal run runner.py::main                             # probe, alpha=1.0
    modal run runner.py::main --hall-alpha 10 --hall-direction random
    modal run runner.py::main --hall-alpha 10 --hall-direction contrast --contrast-rank 64
    modal run runner.py::main --hall-alpha 10 --hall-direction contrast_random --contrast-rank 64   # matched control
    # oracle upper bound: subspace measured on the held-out eval statements (leaky on purpose)
    modal run runner.py::main --hall-alpha 100 --hall-direction contrast --contrast-file data/truth/oracle_quads.jsonl \
        --contrast-no-filter --contrast-nquads 1554 --contrast-tail 4 --no-upload
    modal run runner.py::main --prune-method sparsegpt    # baseline
    modal run --detach runner.py::main ...                # keep running if you close the terminal

The pruned model goes to a private HF repo <your-user>/<run_name>. Logs and the
model also stay on the "hallprune-out" volume.

Evaluate a pruned model (same tasks and few-shot settings as eval_script.py).
Results are copied back to ./results/<model_name>/:

    modal run runner.py::evaluate --model-id nmao7/hallprune-probe-a1.0-mean_diag-llama-3.1-8b
    modal run runner.py::evaluate --model-id ... --truthfulqa-only   # quick check
"""
import subprocess
from pathlib import Path

import modal

REPO = "/root/hallprune"
MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .pip_install("sentencepiece", "protobuf", "tiktoken", "pandas", "pyarrow", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache/hf"})
    .add_local_dir("src", f"{REPO}/src", ignore=["**/.DS_Store", "**/__pycache__", "out/**", "llm_weights/**"])
    .add_local_dir("data", f"{REPO}/data", ignore=["truth/raw/**", "**/.DS_Store"])
    .add_local_dir("tasks", f"{REPO}/tasks", ignore=["**/__pycache__"])
)

app = modal.App("hallprune", image=image)
hf_cache = modal.Volume.from_name("hallprune-hf-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("hallprune-out", create_if_missing=True)


@app.function(
    gpu="H100",
    timeout=4 * 60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def prune(
    prune_method: str = "hallprune",
    sparsity_ratio: float = 0.5,
    percdamp: float = 0.01,
    hall_alpha: float = 1.0,
    hall_alpha_scale: str = "mean_diag",
    hall_direction: str = "probe",
    hall_direction_seed: int = 0,
    contrast_rank: int = 64,
    contrast_nquads: int = 1024,
    contrast_control_weight: float = 1.0,
    contrast_file: str = "",
    contrast_tail: int = 1,
    contrast_no_filter: bool = False,
    layer_schedule: str = "uniform",
    early_sparsity: float = 0.35,
    schedule_file: str = "",
    upload: bool = True,
):
    from huggingface_hub import HfApi

    if prune_method == "hallprune":
        run_name = f"hallprune-{hall_direction}-a{hall_alpha}-{hall_alpha_scale}-llama-3.1-8b"
        if hall_direction in ("contrast", "contrast_random"):
            tag = f"k{contrast_rank}-n{contrast_nquads}" + ("" if contrast_control_weight == 1.0 else f"-b{contrast_control_weight}")
            tag += "" if contrast_tail == 1 else f"-t{contrast_tail}"
            if "oracle" in contrast_file:
                tag = "oracle-" + tag
            run_name = run_name.replace(f"-{hall_direction}-", f"-{hall_direction}-{tag}-")
        if hall_direction in ("random", "contrast_random"):
            run_name = run_name.replace("-llama", f"-s{hall_direction_seed}-llama")
    else:
        # Distinct from the pre-audit *_pruned-llama-3.1-8b repos, so they aren't overwritten
        run_name = f"{prune_method}-pd{percdamp}-llama-3.1-8b"
        if layer_schedule != "uniform":
            tag = layer_schedule + ("" if layer_schedule != "early_step" or early_sparsity == 0.35 else f"{early_sparsity}")
            if layer_schedule == "file":
                tag = Path(schedule_file).stem
            run_name = f"{prune_method}-{tag}-pd{percdamp}-llama-3.1-8b"
    out_dir = f"/out/{run_name}"

    cmd = [
        "python", "src/main.py",
        "--model", MODEL_ID,
        "--cache_dir", "/cache/llm_weights",
        "--prune_method", prune_method,
        "--sparsity_ratio", str(sparsity_ratio),
        "--sparsity_type", "unstructured",
        "--percdamp", str(percdamp),
        "--hall_alpha", str(hall_alpha),
        "--hall_alpha_scale", hall_alpha_scale,
        "--hall_direction", hall_direction,
        "--hall_direction_seed", str(hall_direction_seed),
        "--contrast_rank", str(contrast_rank),
        "--contrast_nquads", str(contrast_nquads),
        "--contrast_control_weight", str(contrast_control_weight),
        "--contrast_tail", str(contrast_tail),
        "--layer_schedule", layer_schedule,
        "--early_sparsity", str(early_sparsity),
        *(["--schedule_file", schedule_file] if schedule_file else []),
        "--save", out_dir,
        "--save_model", out_dir,
    ]
    if contrast_file:
        cmd += ["--contrast_file", contrast_file]
    if contrast_no_filter:
        cmd.append("--contrast_no_filter")
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=REPO, check=True)
    hf_cache.commit()
    out_vol.commit()

    if upload:
        api = HfApi()
        repo_id = f"{api.whoami()['name']}/{run_name}"
        api.create_repo(repo_id=repo_id, private=True, exist_ok=True)
        api.upload_folder(folder_path=out_dir, repo_id=repo_id, repo_type="model")
        print(f"Uploaded to https://huggingface.co/{repo_id}")

    return Path(out_dir, f"log_{prune_method}.txt").read_text()


# Keep in sync with eval_script.py: (tasks, num_fewshot, output_subdir)
EVAL_SUITE = [
    ("truthfulqa_mc2,truthfulqa_mc2_heldout,truthfulqa_mc1_heldout", None, "hallucination_results"),
    ("mmlu", 5, "mmlu_results"),
    ("hellaswag", 10, "hellaswag_results"),
    ("arc_challenge", 25, "arc_c_results"),
    ("winogrande", 5, "winogrande_results"),
]


@app.function(
    gpu="H100",
    timeout=6 * 60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def evaluate_model(model_id: str, truthfulqa_only: bool = False) -> dict[str, bytes]:
    import json
    import sys

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(f"{REPO}/src")
    from lib.eval import eval_ppl

    model_name = model_id.split("/")[-1]
    base_output_dir = Path(f"/out/results/{model_name}")
    base_output_dir.mkdir(parents=True, exist_ok=True)

    # Phase 0: WikiText-2 perplexity
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
    model.seqlen = min(getattr(model.config, "max_position_embeddings", 2048), 2048)
    ppl_score = eval_ppl(args=None, model=model, tokenizer=tokenizer, device=torch.device("cuda:0"))
    print(f"WikiText-2 perplexity: {ppl_score:.4f}")
    ppl_dir = base_output_dir / "perplexity_results"
    ppl_dir.mkdir(exist_ok=True)
    (ppl_dir / "perplexity.json").write_text(json.dumps({"wikitext2_perplexity": ppl_score}, indent=4))
    del model, tokenizer
    torch.cuda.empty_cache()

    # lm_eval tasks
    suite = EVAL_SUITE[:1] if truthfulqa_only else EVAL_SUITE
    for tasks, num_fewshot, output_subdir in suite:
        cmd = [
            "lm_eval",
            "--model", "hf",
            "--model_args", f"pretrained={model_id}",
            "--tasks", tasks,
            "--device", "cuda:0",
            "--batch_size", "auto",
            "--output_path", str(base_output_dir / output_subdir),
            "--include_path", f"{REPO}/tasks",
        ]
        if num_fewshot is not None:
            cmd.extend(["--num_fewshot", str(num_fewshot)])
        print(f"\nRunning {tasks} ({f'{num_fewshot}-shot' if num_fewshot else '0-shot'})...")
        subprocess.run(cmd, cwd=REPO, check=True)
        out_vol.commit()

    hf_cache.commit()
    return {
        str(p.relative_to(base_output_dir)): p.read_bytes()
        for p in base_output_dir.rglob("*") if p.is_file()
    }


# Dense model plus every pruned model on the hallprune-out volume that the probe eval compares
PROBE_EVAL_MODELS = [
    MODEL_ID,
    "/out/sparsegpt-pd0.01-llama-3.1-8b",
    "/out/wanda-pd0.01-llama-3.1-8b",
    "/out/hallprune-probe-a10.0-mean_diag-llama-3.1-8b",
    "/out/hallprune-random-a10.0-mean_diag-s0-llama-3.1-8b",
    "/out/hallprune-contrast-k64-n1024-a10.0-mean_diag-llama-3.1-8b",
    "/out/hallprune-contrast-k64-n1024-a100.0-mean_diag-llama-3.1-8b",
    "/out/hallprune-contrast-k64-n1024-a640.0-mean_diag-llama-3.1-8b",
]


@app.function(
    gpu="H100",
    timeout=60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def probe_eval_model(model_id: str) -> tuple[str, dict]:
    """Truth-probe accuracy on the held-out Bürger true/false sets (see src/lib/probe_eval.py)."""
    import sys

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(f"{REPO}/src")
    from lib.probe_eval import run_probe_eval

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto").eval()
    results = run_probe_eval(model, tokenizer, torch.device("cuda:0"))
    results["model_id"] = model_id
    return model_id, results


@app.local_entrypoint()
def main(
    prune_method: str = "hallprune",
    hall_alpha: float = 1.0,
    hall_alpha_scale: str = "mean_diag",
    hall_direction: str = "probe",
    hall_direction_seed: int = 0,
    contrast_rank: int = 64,
    contrast_nquads: int = 1024,
    contrast_control_weight: float = 1.0,
    contrast_file: str = "",
    contrast_tail: int = 1,
    contrast_no_filter: bool = False,
    percdamp: float = 0.01,
    upload: bool = True,
):
    print(prune.remote(
        prune_method=prune_method,
        percdamp=percdamp,
        hall_alpha=hall_alpha,
        hall_alpha_scale=hall_alpha_scale,
        hall_direction=hall_direction,
        hall_direction_seed=hall_direction_seed,
        contrast_rank=contrast_rank,
        contrast_nquads=contrast_nquads,
        contrast_control_weight=contrast_control_weight,
        contrast_file=contrast_file,
        contrast_tail=contrast_tail,
        contrast_no_filter=contrast_no_filter,
        upload=upload,
    ))


@app.local_entrypoint()
def evaluate(model_id: str, truthfulqa_only: bool = False):
    files = evaluate_model.remote(model_id, truthfulqa_only=truthfulqa_only)
    local_dir = Path("results") / model_id.split("/")[-1]
    for rel_path, data in files.items():
        dest = local_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    print(f"Saved {len(files)} files to {local_dir}/")


@app.local_entrypoint()
def probes(model_ids: str = ""):
    """Probe accuracy for several models in parallel; writes results/<name>/probe_results/probe_accuracy.json.

        modal run runner.py::probes                                  # PROBE_EVAL_MODELS
        modal run runner.py::probes --model-ids /out/a,/out/b
    """
    import json

    ids = [m for m in model_ids.split(",") if m] or PROBE_EVAL_MODELS
    for model_id, results in probe_eval_model.map(ids):
        name = model_id.rstrip("/").split("/")[-1]
        dest = Path("results") / name / "probe_results" / "probe_accuracy.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(results, indent=1))
        best = max(results["layers"], key=lambda l: results["layers"][l]["lr"]["lofo_mean"])
        print(f"{name}: LR lofo layer 12 {results['layers']['12']['lr']['lofo_mean']:.4f}, "
              f"best layer {best} {results['layers'][best]['lr']['lofo_mean']:.4f}")


# Phase 1 diagnostics (src/lib/truth_diagnostics.py): dense first, it is the reference for every test
DIAG_MODELS = [
    MODEL_ID,
    "/out/sparsegpt-pd0.01-llama-3.1-8b",
    "/out/wanda-pd0.01-llama-3.1-8b",
]


@app.function(
    gpu="H100",
    timeout=60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def diag_extract(model_id: str) -> str:
    """Residual-stream activations and True/False judgments on the Bürger sets, saved to /out/diag/."""
    import sys

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(f"{REPO}/src")
    from lib.truth_diagnostics import extract_diag, save_diag

    name = model_id.rstrip("/").split("/")[-1]
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto").eval()
    save_diag(extract_diag(model, tokenizer, torch.device("cuda:0")), f"/out/diag/{name}.npz")
    out_vol.commit()
    return name


@app.function(cpu=16, memory=65536, timeout=4 * 60 * 60, volumes={"/out": out_vol})
def diag_analyze(name: str, dense_name: str) -> tuple[str, dict]:
    import sys

    sys.path.append(f"{REPO}/src")
    from lib.truth_diagnostics import analyze, load_diag

    out_vol.reload()
    return name, analyze(load_diag(f"/out/diag/{name}.npz"), load_diag(f"/out/diag/{dense_name}.npz"))


@app.local_entrypoint()
def diagnostics(model_ids: str = "", skip_extract: bool = False):
    """Phase 1 diagnostics; writes results/<name>/diagnostics/phase1.json.

        modal run runner.py::diagnostics                    # DIAG_MODELS
        modal run runner.py::diagnostics --skip-extract     # re-analyze activations already on the volume
    """
    import json
    import sys

    sys.path.append("src")
    from lib.truth_diagnostics import headline

    ids = [m for m in model_ids.split(",") if m] or DIAG_MODELS
    dense_name = MODEL_ID.split("/")[-1]
    if not skip_extract:
        names = list(diag_extract.map(ids))
    else:
        names = [m.rstrip("/").split("/")[-1] for m in ids]
    for name, res in diag_analyze.starmap([(n, dense_name) for n in names]):
        dest = Path("results") / name / "diagnostics" / "phase1.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(res, indent=1))
        print(f"\n{name} (layer 12; second column is the dense model or a paired number):\n{headline(res)}")


@app.function(
    gpu="H100",
    timeout=60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def lens_extract(model_id: str, n_facts: int = 4000) -> tuple[str, bytes, bytes]:
    """Logit-lens ranks of the true object for CounterFact recall prompts (src/lib/recall_lens.py)."""
    import io
    import sys

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(f"{REPO}/src")
    from lib.recall_lens import lens_ranks, load_recall_facts

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto").eval()
    ranks, probs = lens_ranks(model, tokenizer, load_recall_facts(tokenizer, n_facts), torch.device("cuda:0"))
    out = []
    for a in (ranks, probs):
        buf = io.BytesIO()
        np.save(buf, a)
        out.append(buf.getvalue())
    return model_id.rstrip("/").split("/")[-1], out[0], out[1]


@app.local_entrypoint()
def lens(model_ids: str = "", n_facts: int = 4000):
    """Recall filter + logit lens; writes results/<name>/diagnostics/recall_lens{_ranks.npy,.json}.

        modal run runner.py::lens
    """
    import io
    import json
    import sys

    import numpy as np

    sys.path.append("src")
    from lib.recall_lens import analyze, headline

    ids = [m for m in model_ids.split(",") if m] or DIAG_MODELS
    ranks = {}
    for name, r, p in lens_extract.map(ids, kwargs={"n_facts": n_facts}):
        ranks[name] = np.load(io.BytesIO(r))
        d = Path("results") / name / "diagnostics"
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "recall_lens_ranks.npy", ranks[name])
        np.save(d / "recall_lens_probs.npy", np.load(io.BytesIO(p)))
    dense = MODEL_ID.split("/")[-1]
    for name in ranks:
        if name == dense:
            continue
        res = analyze(ranks[dense], ranks[name])
        (Path("results") / name / "diagnostics" / "recall_lens.json").write_text(json.dumps(res, indent=1))
        print(f"\n{name}:\n{headline(res)}")


@app.function(
    gpu="H100",
    timeout=30 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def recall_final(model_id: str) -> tuple[str, list, list]:
    """Final-layer target ranks/probs on data/truth/recall_facts.jsonl (src/lib/recall_sets.py)."""
    import sys

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(f"{REPO}/src")
    from lib.recall_sets import final_ranks, load_facts

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto").eval()
    r, p = final_ranks(model, tokenizer, load_facts(f"{REPO}/data/truth/recall_facts.jsonl"), torch.device("cuda:0"))
    return model_id.rstrip("/").split("/")[-1], r.tolist(), p.tolist()


@app.local_entrypoint()
def recall_check(model_ids: str = ""):
    """M1 check: the recall metrics reproduce the logit-lens final ranks on the unmodified models."""
    import json
    import sys

    import numpy as np

    sys.path.append("src")
    from lib.recall_sets import all_metrics, groups, load_facts

    ids = [m for m in model_ids.split(",") if m] or DIAG_MODELS
    facts = load_facts()
    dense = MODEL_ID.split("/")[-1]
    lens = {n: np.load(Path("results") / n / "diagnostics" / "recall_lens_ranks.npy")[:, -1]
            for n in (m.rstrip("/").split("/")[-1] for m in ids)}
    out = {n: (np.array(r), np.array(p)) for n, r, p in recall_final.map(ids)}
    for n, (r, p) in out.items():
        print(f"{n}: final ranks identical to logit lens for {(r == lens[n]).mean():.4f} of facts, "
              f"top-1 agreement {((r == 0) == (lens[n] == 0)).mean():.4f}")
    for n in out:
        if n == dense:
            continue
        g = groups(lens[dense], lens[n])
        for label, (r, p) in (("dense", out[dense]), ("pruned", out[n])):
            m = all_metrics(r, p, g, facts)
            print(f"  {n} groups, {label} model: " + json.dumps({s: {k: (round(v, 4) if isinstance(v, float) else v)
                                                                     for k, v in d.items()} for s, d in m.items()}))


M5_PRUNED = ["/out/sparsegpt-pd0.01-llama-3.1-8b", "/out/wanda-pd0.01-llama-3.1-8b"]


@app.function(
    gpu="H100",
    timeout=60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def m5_compare(pruned_id: str) -> tuple[str, bytes, bytes]:
    """Dense vs pruned attention/MLP/residual outputs, per layer (src/lib/layer_outputs.py)."""
    import io
    import sys

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(f"{REPO}/src")
    from lib.layer_outputs import c4_validation_batches, compare_c4, compare_facts
    from lib.recall_sets import load_facts

    dev = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
    dense = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(dev).eval()
    pruned = AutoModelForCausalLM.from_pretrained(pruned_id, torch_dtype=torch.float16).to(dev).eval()
    facts = compare_facts(dense, pruned, tokenizer, load_facts(f"{REPO}/data/truth/recall_facts.jsonl"), dev)
    c4 = compare_c4(dense, pruned, c4_validation_batches(tokenizer), dev)
    out = []
    for arrays in (facts, c4):
        buf = io.BytesIO()
        np.savez(buf, **{k: v.astype(np.float32) for k, v in arrays.items()})
        out.append(buf.getvalue())
    return pruned_id.rstrip("/").split("/")[-1], out[0], out[1]


@app.local_entrypoint()
def m5(pruned_ids: str = ""):
    """M5: writes results/<pruned>/diagnostics/layer_outputs_{facts,c4}.npz and layer_outputs.json.

        modal run runner.py::m5
    """
    import io
    import json
    import sys

    import numpy as np

    sys.path.append("src")
    from lib.layer_outputs import headline, summarize

    ids = [m for m in pruned_ids.split(",") if m] or M5_PRUNED
    for name, fb, cb in m5_compare.map(ids):
        d = Path("results") / name / "diagnostics"
        (d / "layer_outputs_facts.npz").write_bytes(fb)
        (d / "layer_outputs_c4.npz").write_bytes(cb)
        facts = dict(np.load(io.BytesIO(fb)))
        c4 = dict(np.load(io.BytesIO(cb)))
        g = json.loads((d / "recall_groups.json").read_text())
        idx = {k: np.array(sorted(v["fit"] + v["test"])) for k, v in g.items()}
        other = np.setdiff1d(np.arange(len(facts["e2e_mlp_ratio"])), np.concatenate(list(idx.values())))
        summ = {"forgotten": summarize(facts, idx["forgotten"]), "kept": summarize(facts, idx["kept"]),
                "other_facts": summarize(facts, other), "c4": summarize(c4)}
        (d / "layer_outputs.json").write_text(json.dumps(summ, indent=1))
        print(f"\n{name} (medians):\n{headline({k: summ[k] for k in ('forgotten', 'kept', 'c4')})}")


@app.function(
    gpu="H100",
    timeout=90 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def m34_sweep(pruned_id: str, forgotten: list, kept: list) -> tuple[str, list]:
    """M3 + M4 layer-restore / reverse sweep (src/lib/weight_mix.py) on the forgotten + kept facts."""
    import sys

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(f"{REPO}/src")
    from lib.recall_sets import load_facts
    from lib.weight_mix import linear_names, run_sweep, sweep_configs

    dev = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
    dense = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(dev).eval()
    pruned = AutoModelForCausalLM.from_pretrained(pruned_id, torch_dtype=torch.float16).to(dev).eval()
    all_facts = load_facts(f"{REPO}/data/truth/recall_facts.jsonl")
    idx = sorted(forgotten + kept)
    facts = [all_facts[i] for i in idx]
    fset = set(forgotten)
    grp = {"forgotten": np.array([i in fset for i in idx]), "kept": np.array([i not in fset for i in idx])}
    # M5 pointed at layer-20 attention and the layer 24-29 MLPs; test that prediction directly
    cfgs = sweep_configs(32) + [
        ("restore_pred_attn20", "restore", linear_names([20], "attn")),
        ("restore_pred_mlp24-29", "restore", linear_names(range(24, 30), "mlp")),
        ("restore_pred_attn20_mlp24-29", "restore", linear_names([20], "attn") + linear_names(range(24, 30), "mlp")),
        ("restore_pred_layers20-29_both", "restore", linear_names(range(20, 30))),
    ]
    rows = run_sweep(dense, pruned, tokenizer, facts, grp, dev, cfgs)
    return pruned_id.rstrip("/").split("/")[-1], rows


@app.local_entrypoint()
def m34(pruned_ids: str = ""):
    """M3 + M4: writes results/<pruned>/diagnostics/layer_restore.json.

        modal run runner.py::m34
    """
    import json
    import sys

    sys.path.append("src")
    from lib.weight_mix import summarize_sweep

    ids = [m for m in pruned_ids.split(",") if m] or M5_PRUNED
    args = []
    for m in ids:
        g = json.loads((Path("results") / m.rstrip("/").split("/")[-1] / "diagnostics" / "recall_groups.json").read_text())
        args.append((m, g["forgotten"]["fit"] + g["forgotten"]["test"], g["kept"]["fit"] + g["kept"]["test"]))
    for name, rows in m34_sweep.starmap(args):
        (Path("results") / name / "diagnostics" / "layer_restore.json").write_text(json.dumps(rows, indent=1))
        pred = [r for r in rows if r["label"].startswith("restore_pred_")]
        print(f"\n{name}:\n{summarize_sweep([r for r in rows if not r['label'].startswith('restore_pred_')])}")
        print("  M5 predictions: " + ", ".join(f"{r['label'][13:]} {r['recovery']:.3f}/{r['kept_retained']:.2f}" for r in pred))


@app.function(
    gpu="H100",
    timeout=90 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def c4_control_sweep(pruned_id: str, forgotten: list, kept: list) -> tuple[str, list]:
    """C4 control for M3/M4: C4 loss and fact NLL for every restore/reverse config."""
    import sys

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(f"{REPO}/src")
    from lib.layer_outputs import c4_validation_batches
    from lib.recall_sets import load_facts
    from lib.weight_mix import run_lm_sweep, sweep_configs

    dev = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
    dense = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(dev).eval()
    pruned = AutoModelForCausalLM.from_pretrained(pruned_id, torch_dtype=torch.float16).to(dev).eval()
    all_facts = load_facts(f"{REPO}/data/truth/recall_facts.jsonl")
    idx = sorted(forgotten + kept)
    fset = set(forgotten)
    grp = {"forgotten": np.array([i in fset for i in idx]), "kept": np.array([i not in fset for i in idx])}
    docs = c4_validation_batches(tokenizer, n_docs=64, seqlen=256)
    rows = run_lm_sweep(dense, pruned, tokenizer, [all_facts[i] for i in idx], grp, docs, dev, sweep_configs(32))
    return pruned_id.rstrip("/").split("/")[-1], rows


@app.local_entrypoint()
def c4_control(pruned_ids: str = ""):
    """Writes results/<pruned>/diagnostics/layer_restore_c4.json and compares fact vs C4 recovery.

        modal run runner.py::c4_control
    """
    import json
    import sys

    import numpy as np

    sys.path.append("src")
    from lib.weight_mix import lm_fractions

    ids = [m for m in pruned_ids.split(",") if m] or M5_PRUNED
    args = []
    for m in ids:
        g = json.loads((Path("results") / m.rstrip("/").split("/")[-1] / "diagnostics" / "recall_groups.json").read_text())
        args.append((m, g["forgotten"]["fit"] + g["forgotten"]["test"], g["kept"]["fit"] + g["kept"]["test"]))
    for name, rows in c4_control_sweep.starmap(args):
        d = Path("results") / name / "diagnostics"
        rows = lm_fractions(rows)
        (d / "layer_restore_c4.json").write_text(json.dumps(rows, indent=1))
        top1 = {r["label"]: r for r in json.loads((d / "layer_restore.json").read_text())}
        by = {r["label"]: r for r in rows}
        b = by["base_dense"], by["base_pruned"]
        print(f"\n{name}: C4 loss dense {b[0]['c4_loss']:.3f} pruned {b[1]['c4_loss']:.3f}; "
              f"forgotten-fact NLL dense {b[0]['fact_nll_forgotten']:.2f} pruned {b[1]['fact_nll_forgotten']:.2f}")
        print("  restore block        part   fact top-1 recov  fact NLL closed  C4 loss closed")
        for s in range(0, 32, 8):
            for part in ("mlp", "both"):
                lab = f"restore_block_{s}-{s + 7}_{part}"
                print(f"    {s:2d}-{s + 7:<2d}              {part:5s}  {top1[lab]['recovery']:12.3f}"
                      f"  {by[lab]['fact_nll_forgotten_closed']:14.3f}  {by[lab]['c4_loss_closed']:14.3f}")
        print("  reverse block        part   fact top-1 repro  fact NLL repro   C4 loss repro")
        for s in range(0, 32, 8):
            lab = f"reverse_block_{s}-{s + 7}_both"
            print(f"    {s:2d}-{s + 7:<2d}              both   {top1[lab]['reproduced']:12.3f}"
                  f"  {by[lab]['fact_nll_forgotten_reproduced']:14.3f}  {by[lab]['c4_loss_reproduced']:14.3f}")
        singles = [f"restore_layer_{l}_{p}" for l in range(32) for p in ("attn", "mlp")]
        f_ = np.array([by[s]["fact_nll_forgotten_closed"] for s in singles])
        c_ = np.array([by[s]["c4_loss_closed"] for s in singles])
        print(f"  single-layer restores: corr(fact NLL closed, C4 closed) = {np.corrcoef(f_, c_)[0, 1]:.2f}")
        top_c4 = sorted(singles, key=lambda s: -by[s]["c4_loss_closed"])[:6]
        print("  top single layers by C4 closed: " + ", ".join(f"{s[14:]} {by[s]['c4_loss_closed']:.3f}" for s in top_c4))
        print("  cumulative 0..k  fact NLL / C4 closed: " + " ".join(
            f"k{k}:{by[f'restore_upto_{k}']['fact_nll_forgotten_closed']:.2f}/{by[f'restore_upto_{k}']['c4_loss_closed']:.2f}"
            for k in (1, 3, 5, 7, 15, 23)))


# Layer-wise sparsity baselines (src/lib/layer_schedule.py), all at 50% overall
SCHEDULE_RUNS = [(m, s) for m in ("wanda", "sparsegpt") for s in ("owl", "alpha", "early_step")]


@app.function(
    gpu="H100",
    timeout=30 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def schedule_eval(model_ids: list, save: bool = False) -> list:
    """Lean eval, all models in one container: recall ranks on the 4,000 facts and held-out C4 loss (the
    same 64 x 256 docs as the C4 control), plus per-layer sparsity, perplexity from the pruning log and
    the schedule."""
    import json
    import sys

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(f"{REPO}/src")
    from lib.layer_outputs import c4_validation_batches
    from lib.recall_sets import final_ranks, load_facts
    from lib.weight_mix import c4_loss

    dev = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
    facts = load_facts(f"{REPO}/data/truth/recall_facts.jsonl")
    docs = c4_validation_batches(tokenizer, n_docs=64, seqlen=256)
    out = []
    for model_id in model_ids:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to(dev).eval()
        r, p = final_ranks(model, tokenizer, facts, dev)
        lin = [[m for m in layer.modules() if isinstance(m, torch.nn.Linear)] for layer in model.model.layers]
        zeros = [sum((m.weight == 0).sum().item() for m in ms) / sum(m.weight.numel() for m in ms) for ms in lin]
        log = next(Path(model_id).glob("log_*.txt"))
        out.append({"name": model_id.rstrip("/").split("/")[-1], "ranks": r.tolist(), "probs": p.tolist(),
                    "c4_loss": c4_loss(model, docs, dev), "layer_sparsity": zeros,
                    "wikitext_ppl": float(log.read_text().split()[-1]),
                    "schedule": json.loads(Path(model_id, "layer_ratios.json").read_text())})
        del model
        torch.cuda.empty_cache()
        if save:  # survive a dropped client: results on the volume, fetch with runner.py::fetch
            d = Path("/out/results", out[-1]["name"], "diagnostics")
            d.mkdir(parents=True, exist_ok=True)
            (d / "schedule_eval.json").write_text(json.dumps(out[-1]))
            out_vol.commit()
    return out


@app.local_entrypoint()
def schedule_eval_spawn(model_ids: str):
    """modal run --detach runner.py::schedule_eval_spawn --model-ids /out/a,/out/b  (fire and forget)"""
    print(schedule_eval.spawn([m for m in model_ids.split(",") if m], save=True).object_id)


@app.local_entrypoint()
def schedules(methods: str = "wanda", skip_prune: bool = True, schedule_files: str = ""):
    """OWL / AlphaPruning / early_step layer schedules vs uniform, on fact recall, C4 loss and WikiText-2
    perplexity. Dense and uniform numbers come from results already on disk (logit-lens final ranks, the
    C4 control's base rows, the pruning logs), so only the scheduled models use the GPU.
    Writes results/layer_schedules.json.

        modal run runner.py::schedules                    # Wanda models already on the volume
        modal run runner.py::schedules --methods wanda,sparsegpt --no-skip-prune
    """
    import json

    import numpy as np

    meths = methods.split(",")
    files = [f for f in schedule_files.split(",") if f]
    if files:  # per-matrix schedules from data/schedules/*.json instead of the built-in ones
        todo = [(m, Path(f).stem) for m in meths for f in files]
        kw = [dict(layer_schedule="file", schedule_file=f) for m in meths for f in files]
    else:
        todo = [(m, s) for m, s in SCHEDULE_RUNS if m in meths]
        kw = [dict(layer_schedule=s) for m, s in todo]
    if not skip_prune:
        calls = [prune.spawn(prune_method=m, upload=False, **k) for (m, _), k in zip(todo, kw)]
        for (m, s), c in zip(todo, calls):
            print(f"pruned {m} {s}:\n{c.get()}")
    res = schedule_eval.remote([f"/out/{m}-{s}-pd0.01-llama-3.1-8b" for m, s in todo])

    R = Path("results")
    dense_rank = np.load(R / MODEL_ID.split("/")[-1] / "diagnostics" / "recall_lens_ranks.npy")[:, -1]
    d_ok = dense_rank == 0
    UNIFORM_PPL = {"wanda": 10.72, "sparsegpt": 10.4534}  # log_*.txt of the uniform runs on the volume
    rows = []
    for m in meths:
        u = R / f"{m}-pd0.01-llama-3.1-8b" / "diagnostics"
        base = {r["label"]: r for r in json.loads((u / "layer_restore_c4.json").read_text())}
        d_c4, u_c4 = base["base_dense"]["c4_loss"], base["base_pruned"]["c4_loss"]
        u_ok = np.load(u / "recall_lens_ranks.npy")[:, -1] == 0
        fg = d_ok & ~u_ok
        rows.append({"name": f"{m}-uniform", "recall_of_dense_known": float(u_ok[d_ok].mean()),
                     "n_forgotten": int(fg.sum()), "recovers_uniform_forgotten": 0.0, "newly_forgotten": 0,
                     "c4_loss": u_c4, "c4_gap_vs_uniform": 1.0, "wikitext_ppl": UNIFORM_PPL[m], "sparsity_0_7": 0.5})
        for r in (x for x in res if x["name"].startswith(m + "-")):
            ok = np.array(r["ranks"]) == 0
            sp = np.array(r["layer_sparsity"])
            out = R / r["name"] / "diagnostics"
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / "recall_final_ranks.npy", np.array(r["ranks"], dtype=np.int32))
            rows.append({"name": r["name"], "recall_of_dense_known": float(ok[d_ok].mean()),
                         "n_forgotten": int((d_ok & ~ok).sum()), "recovers_uniform_forgotten": float(ok[fg].mean()),
                         "newly_forgotten": int((d_ok & u_ok & ~ok).sum()), "c4_loss": r["c4_loss"],
                         "c4_gap_vs_uniform": (r["c4_loss"] - d_c4) / (u_c4 - d_c4), "wikitext_ppl": r["wikitext_ppl"],
                         "sparsity_0_7": float(sp[:8].mean()), "sparsity_overall": float(sp.mean()),
                         "layer_sparsity": r["layer_sparsity"], "schedule": r["schedule"]})
    prev = json.loads((R / "layer_schedules.json").read_text()) if (R / "layer_schedules.json").exists() else []
    names = {r["name"] for r in rows}
    rows = [r for r in prev if r["name"] not in names] + rows  # keep earlier schedules, refresh these
    (R / "layer_schedules.json").write_text(json.dumps(rows, indent=1))

    print(f"\ndense-known facts: {int(d_ok.sum())}")
    print(f"{'model':38s} recall  forgot  recovered  new-forgot  C4 loss  C4 gap  wiki ppl  sp0-7")
    for row in rows:
        print(f"{row['name']:38s} {row['recall_of_dense_known']:.3f}  {row['n_forgotten']:6d}  "
              f"{row['recovers_uniform_forgotten']:9.3f}  {row['newly_forgotten']:10d}  {row['c4_loss']:.3f}  "
              f"{row['c4_gap_vs_uniform']:6.2f}  {row['wikitext_ppl']:8.2f}  {row['sparsity_0_7']:.3f}")


@app.function(
    gpu="H100",
    timeout=40 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def subject_compare(pruned_id: str) -> tuple[str, bytes]:
    """M5 at every prompt position (subject tokens, other tokens, last token), dense vs pruned."""
    import io
    import sys

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(f"{REPO}/src")
    from lib.layer_outputs import compare_facts_positions, prompt_positions
    from lib.recall_sets import load_facts

    dev = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
    facts = load_facts(f"{REPO}/data/truth/recall_facts.jsonl")
    fi, pos, role = prompt_positions(AutoTokenizer.from_pretrained(MODEL_ID), facts)
    dense = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(dev).eval()
    pruned = AutoModelForCausalLM.from_pretrained(pruned_id, torch_dtype=torch.float16).to(dev).eval()
    arrays = compare_facts_positions(dense, pruned, tokenizer, facts, fi, pos, dev)
    buf = io.BytesIO()
    np.savez(buf, fact=fi, pos=pos, role=role, **{k: v.astype(np.float32) for k, v in arrays.items()})
    return pruned_id.rstrip("/").split("/")[-1], buf.getvalue()


@app.local_entrypoint()
def subject_damage(pruned_ids: str = "/out/wanda-pd0.01-llama-3.1-8b"):
    """Is local pruning damage larger at subject tokens than at other tokens / C4? (H1 vs H2)
    Writes results/<pruned>/diagnostics/layer_outputs_positions.npz.

        modal run runner.py::subject_damage
    """
    import io
    import json

    import numpy as np

    for name, b in map(lambda m: subject_compare.remote(m), [m for m in pruned_ids.split(",") if m]):
        d = Path("results") / name / "diagnostics"
        (d / "layer_outputs_positions.npz").write_bytes(b)
        a = dict(np.load(io.BytesIO(b)))
        c4 = dict(np.load(d / "layer_outputs_c4.npz"))
        g = json.loads((d / "recall_groups.json").read_text())
        fg = set(g["forgotten"]["fit"] + g["forgotten"]["test"])
        kp = set(g["kept"]["fit"] + g["kept"]["test"])
        grp = np.array([0 if f in fg else 1 if f in kp else 2 for f in a["fact"]])
        layers = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24)
        for key in ("local_mlp_relerr", "local_attn_relerr", "e2e_resid_relerr"):
            print(f"\n{name} {key} (median)   " + " ".join(f"L{l:<4d}" for l in layers))
            print(f"  {'C4 tokens':28s}" + " ".join(f"{np.median(c4[key][:, l]):.3f}" for l in layers))
            for r, rn in ((0, "subject (not last)"), (1, "subject last"), (2, "other prompt"), (3, "prompt last")):
                for gi, gn in ((0, "forgot"), (1, "kept")):
                    sel = (a["role"] == r) & (grp == gi)
                    print(f"  {rn + ' ' + gn:28s}" + " ".join(f"{np.median(a[key][sel, l]):.3f}" for l in layers))


@app.function(
    gpu="H100",
    timeout=75 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def subject_hessian_run(rhos: list, layers: list) -> dict:
    """Prune only `layers` with SparseGPT, plain (rho 0) vs with the subject-token Hessian term; score
    fact recall, C4 loss and local damage at subject vs other tokens (src/lib/subject_hessian.py)."""
    import sys

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(f"{REPO}/src")
    from lib.data import get_loaders
    from lib.layer_outputs import c4_validation_batches, compare_facts_positions, prompt_positions
    from lib.recall_sets import final_ranks, load_facts
    from lib.subject_hessian import prune_layers, subject_calibration
    from lib.weight_mix import WeightMixer, c4_loss, linear_names

    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
    fast = AutoTokenizer.from_pretrained(MODEL_ID)
    dense = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(dev).eval()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(dev).eval()
    model.seqlen = 2048
    facts = load_facts(f"{REPO}/data/truth/recall_facts.jsonl")
    fi, pos, role = prompt_positions(fast, facts)
    docs = c4_validation_batches(tok, n_docs=64, seqlen=256)
    calib, _ = get_loaders("c4", nsamples=128, seed=0, seqlen=2048, tokenizer=tok)
    subj, _ = subject_calibration(fast, {f["subject"] for f in facts}, n=2000)

    d_rank, _ = final_ranks(dense, tok, facts, dev)
    out = {"dense": {"ranks": d_rank.tolist(), "c4_loss": c4_loss(dense, docs, dev)}, "runs": []}
    reset = WeightMixer(target=model, source=dense)
    for rho in rhos:
        reset.apply(linear_names(layers))  # start each condition from dense weights
        reset.backup.clear()
        stats = prune_layers(model, calib, subj, dev, layers=layers, rho=rho)
        r, _ = final_ranks(model, tok, facts, dev)
        a = compare_facts_positions(dense, model, tok, facts, fi, pos, dev)
        summ = {k: {str(rr): np.median(a[k][role == rr], 0).round(4).tolist() for rr in range(4)}
                for k in ("local_mlp_relerr", "local_attn_relerr", "e2e_resid_relerr")}
        out["runs"].append({"rho": rho, "ranks": r.tolist(), "c4_loss": c4_loss(model, docs, dev),
                            "damage": summ, "stats": stats})
        print(f"rho {rho}: recall top-1 {(r == 0).mean():.4f}, c4 {out['runs'][-1]['c4_loss']:.4f}")
    return out


@app.local_entrypoint()
def subject_hessian(rhos: str = "0,0.25,0.5", n_layers: int = 8):
    """Writes results/subject_hessian.json.

        modal run runner.py::subject_hessian
    """
    import json

    import numpy as np

    res = subject_hessian_run.remote([float(x) for x in rhos.split(",")], list(range(n_layers)))
    Path("results/subject_hessian.json").write_text(json.dumps(res))
    facts = json.loads("[" + ",".join(Path("data/truth/recall_facts.jsonl").read_text().splitlines()) + "]")
    split = np.array([f["split"] for f in facts])
    d_ok = np.array(res["dense"]["ranks"]) == 0
    base = None
    print(f"\nSparseGPT on layers 0-{n_layers - 1} only; {int(d_ok.sum())} dense-known facts; "
          f"dense C4 loss {res['dense']['c4_loss']:.4f}")
    print("  rho   recall  fit    test   forgot  fixed broke  C4 loss | local err L0-3 subj/other: MLP        attn"
          "       | e2e subj-last L4  L8   | e2e prompt-last L8 L16")
    for run in res["runs"]:
        ok = np.array(run["ranks"]) == 0
        base = ok if base is None else base
        dm = run["damage"]
        loc = lambda k, rr: np.mean(dm[k][rr][:4])
        subj = lambda k: (np.mean(dm[k]["0"][:4]) + np.mean(dm[k]["1"][:4])) / 2
        print(f"  {run['rho']:<4}  {ok[d_ok].mean():.3f}  {ok[d_ok & (split == 'fit')].mean():.3f}  "
              f"{ok[d_ok & (split == 'test')].mean():.3f}  {int((d_ok & ~ok).sum()):6d}  {int((d_ok & ok & ~base).sum()):5d} "
              f"{int((d_ok & base & ~ok).sum()):5d}  {run['c4_loss']:.4f} |   "
              f"{subj('local_mlp_relerr'):.3f}/{loc('local_mlp_relerr', '2'):.3f}  "
              f"{subj('local_attn_relerr'):.3f}/{loc('local_attn_relerr', '2'):.3f} |   "
              f"{dm['e2e_resid_relerr']['1'][4]:.3f} {dm['e2e_resid_relerr']['1'][8]:.3f} |   "
              f"{dm['e2e_resid_relerr']['3'][8]:.3f} {dm['e2e_resid_relerr']['3'][16]:.3f}")


@app.function(
    gpu="H100",
    timeout=3 * 60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def damage_sweep(pruned_id: str, fact_idx: list, levels: list, offsets: list = None) -> list:
    """Per-group damage curves around a Wanda model (src/lib/damage_curves.py). If the model has a
    layer_ratios.json (a per-layer or per-matrix schedule), that is the base and groups move by `offsets`."""
    import json
    import sys

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(f"{REPO}/src")
    from lib.damage_curves import input_norms, sweep
    from lib.data import get_loaders
    from lib.layer_outputs import c4_validation_batches
    from lib.recall_sets import load_facts

    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
    dense = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(dev).eval()
    pruned = AutoModelForCausalLM.from_pretrained(pruned_id, torch_dtype=torch.float16).to(dev).eval()
    pruned.seqlen = 2048
    facts = load_facts(f"{REPO}/data/truth/recall_facts.jsonl")
    facts = [facts[i] for i in fact_idx]
    c4_docs = c4_validation_batches(tok, n_docs=64, seqlen=256)
    wiki, _ = get_loaders("wikitext2", nsamples=32, seed=1, seqlen=1024, tokenizer=tok)
    wiki_docs = torch.cat([x for x, _ in wiki])
    calib, _ = get_loaders("c4", nsamples=128, seed=0, seqlen=2048, tokenizer=tok)
    norms = input_norms(pruned, calib, dev)
    base = None
    sched = Path(pruned_id, "layer_ratios.json")
    if sched.exists():
        sc = json.loads(sched.read_text())
        base = {"attn": sc["attn"], "mlp": sc["mlp"]} if "attn" in sc else {"attn": sc["ratios"], "mlp": sc["ratios"]}
    return sweep(pruned, dense, tok, facts, c4_docs, wiki_docs, dev, norms, levels=tuple(levels), base=base,
                 offsets=tuple(offsets) if offsets else None)


@app.local_entrypoint()
def damage_curves(pruned_id: str = "/out/wanda-pd0.01-llama-3.1-8b", levels: str = "0.3,0.6,0.7", offsets: str = ""):
    """Writes results/<pruned>/diagnostics/damage_curves.json.

        modal run runner.py::damage_curves
    """
    import json

    import numpy as np

    dense = np.load(Path("results") / MODEL_ID.split("/")[-1] / "diagnostics" / "recall_lens_ranks.npy")[:, -1]
    idx = np.where(dense == 0)[0].tolist()
    lv = [float(x) for x in levels.split(",")]
    off = [float(x) for x in offsets.split(",")] if offsets else None
    rows = damage_sweep.remote(pruned_id, idx, lv, off)
    name = pruned_id.rstrip("/").split("/")[-1]
    d = Path("results") / name / "diagnostics"
    d.mkdir(parents=True, exist_ok=True)
    (d / "damage_curves.json").write_text(json.dumps({"fact_idx": idx, "rows": rows}))
    if off:  # non-uniform base: short summary per group, ordered by sparsity
        base = rows[0]
        bf = np.mean(base["fact_nll"])
        print(f"\nbase: fact NLL {bf:.3f}  C4 {base['c4_loss']:.4f}  wiki {base['wiki_loss']:.4f}")
        for part in ("mlp", "attn"):
            for l in range(32):
                rr = sorted((r for r in rows[1:] if r["layer"] == l and r["part"] == part), key=lambda r: r["s"])
                print(f"  L{l:<2d} {part:4s} base {base['base_' + part][l]:.2f}: " + "  ".join(
                    f"s={r['s']:.2f} fact {np.mean(r['fact_nll']) - bf:+.3f} c4 {1000 * (r['c4_loss'] - base['c4_loss']):+.1f}"
                    f" wiki {1000 * (r['wiki_loss'] - base['wiki_loss']):+.1f}" for r in rr))
        return

    base = rows[0]
    bf, bc, bw = np.mean(base["fact_nll"]), base["c4_loss"], base["wiki_loss"]
    by = {(r["layer"], r["part"], r["s"]): r for r in rows[1:]}
    print(f"\nbase (uniform): fact NLL {bf:.3f}  C4 {bc:.4f}  wiki {bw:.4f}")
    print("change vs uniform when one group moves:   fact NLL @" + "/".join(map(str, lv)) +
          "      C4 x1000 @ same      wiki x1000 @ same")
    for part in ("mlp", "attn"):
        for l in range(32):
            rr = [by[(l, part, s)] for s in lv]
            print(f"  L{l:<2d} {part:4s}  " + " ".join(f"{np.mean(r['fact_nll']) - bf:+.3f}" for r in rr) + "   "
                  + " ".join(f"{1000 * (r['c4_loss'] - bc):+6.1f}" for r in rr) + "   "
                  + " ".join(f"{1000 * (r['wiki_loss'] - bw):+6.1f}" for r in rr))
    if 0.6 in lv and 0.7 in lv:
        for key, f in (("fact NLL", lambda r: np.mean(r["fact_nll"]) - bf), ("C4", lambda r: r["c4_loss"] - bc),
                       ("wiki", lambda r: r["wiki_loss"] - bw)):
            ratios = [f(by[(l, p, 0.7)]) / f(by[(l, p, 0.6)]) for l in range(32) for p in ("attn", "mlp")
                      if f(by[(l, p, 0.6)]) > 1e-3 * (1 if key == "fact NLL" else 0.1)]
            print(f"  curvature {key}: median damage(70%)/damage(60%) = {np.median(ratios):.2f} "
                  f"(2.0 = linear) over {len(ratios)} groups")


# Zero-shot suite (as in the Wanda/OWL papers) + MMLU, then closed-book QA in a different format from
# CounterFact (free-text answers to questions, not single-token sentence completion).
BENCH_SUITE = [
    ("boolq,rte,hellaswag,winogrande,arc_easy,arc_challenge,openbookqa,mmlu", 0, None, "zeroshot"),
    ("nq_open", 1, None, "nq_open"),
    ("triviaqa", 1, 5000, "triviaqa"),
]
BENCH_MODELS = [
    MODEL_ID,
    "/out/wanda-pd0.01-llama-3.1-8b",
    "/out/wanda-owl-pd0.01-llama-3.1-8b",
    "/out/wanda-kpa2r10-pd0.01-llama-3.1-8b",
]


@app.function(
    gpu="H100",
    timeout=40 * 60,  # spending cap: the full suite takes about 25 minutes on an 8B model
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def bench_eval(model_id: str, limit: int = 0, only: str = "") -> dict[str, bytes]:
    """lm-eval on BENCH_SUITE. limit > 0 caps every task (smoke test). only: comma list of suite names
    (zeroshot, nq_open, triviaqa). A failed group doesn't stop the rest."""
    name = model_id.rstrip("/").split("/")[-1]
    out_dir = Path(f"/out/results/{name}/bench_results" + (f"_limit{limit}" if limit else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = set(only.split(",")) if only else None
    for tasks, shots, task_limit, sub in BENCH_SUITE:
        if keep is not None and sub not in keep:
            continue
        cmd = ["lm_eval", "--model", "hf", "--model_args", f"pretrained={model_id},dtype=float16",
               "--tasks", tasks, "--num_fewshot", str(shots), "--device", "cuda:0", "--batch_size", "auto",
               "--output_path", str(out_dir / sub), "--seed", "0"]
        lim = limit or task_limit
        if lim:
            cmd += ["--limit", str(lim)]
        if sub != "zeroshot":
            cmd += ["--log_samples"]  # keep generations to check exact-match scoring
        print(f"\n{name}: {tasks} ({shots}-shot, limit {lim})", flush=True)
        r = subprocess.run(cmd, cwd=REPO)
        if r.returncode:
            print(f"FAILED ({r.returncode}): {tasks}", flush=True)
        out_vol.commit()
    return {str(p.relative_to(out_dir.parent)): p.read_bytes() for p in out_dir.rglob("*") if p.is_file()}


@app.local_entrypoint()
def bench(model_ids: str = "", limit: int = 0, only: str = ""):
    """modal run runner.py::bench [--limit 10] [--only nq_open,triviaqa]   (models run in parallel containers)."""
    ids = [m for m in model_ids.split(",") if m] or BENCH_MODELS
    for model_id, files in zip(ids, bench_eval.map(ids, kwargs={"limit": limit, "only": only}, return_exceptions=True)):
        name = model_id.rstrip("/").split("/")[-1]
        if isinstance(files, Exception):
            print(f"{name}: FAILED {files!r}")
            continue
        for rel, data in files.items():
            dest = Path("results") / name / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        print(f"{name}: saved {len(files)} files to results/{name}/")


@app.function(
    gpu="H100",
    timeout=2 * 60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def qa_sweep(pruned_id: str, fact_idx: list, offsets: list, n_trivia: int = 2000, n_nq: int = 3000,
             limit_cfgs: int = 0) -> dict:
    """Damage curves on closed-book QA (TriviaQA + NQ-open TRAIN questions the dense model answers), around a
    Wanda model, at the same group offsets as damage_sweep. Scores only the QA answer NLL: the C4, WikiText
    and CounterFact rows of the same base and offsets already exist (damage_curves.json). Also returns the
    dense model's CounterFact NLL, to put both formats on the scale of the dense-to-base gap."""
    import json
    import sys
    import time

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(f"{REPO}/src")
    from lib.damage_curves import GroupSparsity, input_norms, sweep
    from lib.data import get_loaders
    from lib.qa_sets import answer_nll, dense_known, load_items
    from lib.recall_sets import final_ranks, load_facts

    dev = torch.device("cuda:0")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
    dense = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(dev).eval()
    items = load_items("triviaqa", n_trivia, seed=0) + load_items("nq_open", n_nq, seed=0)
    kept = dense_known(dense, tok, items, dev)
    by = {t: [it for it in kept if it["task"] == t] for t in ("triviaqa", "nq_open")}
    print({t: f"{len(v)} / {n}" for (t, v), n in zip(by.items(), (n_trivia, n_nq))},
          f"dense-known ({time.time() - t0:.0f}s)", flush=True)
    facts = load_facts(f"{REPO}/data/truth/recall_facts.jsonl")
    _, p = final_ranks(dense, tok, [facts[i] for i in fact_idx], dev)
    dense_fact_nll = (-np.log(np.clip(p, 1e-12, None))).round(4).tolist()

    pruned = AutoModelForCausalLM.from_pretrained(pruned_id, torch_dtype=torch.float16).to(dev).eval()
    pruned.seqlen = 2048
    calib, _ = get_loaders("c4", nsamples=128, seed=0, seqlen=2048, tokenizer=tok)
    norms = input_norms(pruned, calib, dev)
    sc = json.loads(Path(pruned_id, "layer_ratios.json").read_text())
    base = {"attn": sc["attn"], "mlp": sc["mlp"]} if "attn" in sc else {"attn": sc["ratios"], "mlp": sc["ratios"]}

    def score(model):
        return {f"{t}_nll": [round(v, 4) for v in answer_nll(model, tok, [it["prompt"] for it in v],
                                                              [it["answer"] for it in v], dev)]
                for t, v in by.items()}

    n_layers = 2 if limit_cfgs else 32
    rows = sweep(pruned, dense, tok, None, None, None, dev, norms, base=base, offsets=tuple(offsets),
                 score_fn=score, n_layers=n_layers)
    res = {"items": [{k: it[k] for k in ("task", "question", "aliases", "answer", "dense_nll")} for it in kept],
           "dense_fact_nll": dense_fact_nll, "rows": rows, "fact_idx": fact_idx}
    # also on the volume, so a detached run survives the local client disconnecting
    name = pruned_id.rstrip("/").split("/")[-1]
    out = Path(f"/out/results/{name}/diagnostics/qa_damage_curves{'_smoke' if limit_cfgs else ''}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    out_vol.commit()
    return res


@app.local_entrypoint()
def qa_curves(pruned_id: str = "/out/wanda-owl-pd0.01-llama-3.1-8b", offsets: str = "-0.2,0.1,0.2",
              n_trivia: int = 2000, n_nq: int = 3000, smoke: bool = False):
    """QA damage curves around a Wanda model; writes results/<pruned>/diagnostics/qa_damage_curves.json.
    --smoke: 200 + 300 questions, layers 0-1 only."""
    import json

    name = pruned_id.rstrip("/").split("/")[-1]
    d = json.loads((Path("results") / name / "diagnostics" / "damage_curves.json").read_text())
    if smoke:
        n_trivia, n_nq = 200, 300
    res = qa_sweep.remote(pruned_id, d["fact_idx"], [float(o) for o in offsets.split(",")], n_trivia, n_nq,
                          limit_cfgs=int(smoke))
    res["fact_idx"] = d["fact_idx"]
    out = Path("results") / name / "diagnostics" / ("qa_damage_curves_smoke.json" if smoke else "qa_damage_curves.json")
    out.write_text(json.dumps(res))
    print(f"wrote {out}: {len(res['items'])} QA items, {len(res['rows'])} rows")


@app.local_entrypoint()
def qa_curves_spawn(pruned_id: str = "/out/wanda-owl-pd0.01-llama-3.1-8b", offsets: str = "-0.2,0.1,0.2",
                    n_trivia: int = 2000, n_nq: int = 4000):
    """Fire-and-forget qa_sweep: run with `modal run --detach`. The result lands on the volume at
    results/<pruned>/diagnostics/qa_damage_curves.json; fetch it with `modal volume get`."""
    import json

    name = pruned_id.rstrip("/").split("/")[-1]
    d = json.loads((Path("results") / name / "diagnostics" / "damage_curves.json").read_text())
    call = qa_sweep.spawn(pruned_id, d["fact_idx"], [float(o) for o in offsets.split(",")], n_trivia, n_nq)
    print(f"spawned {call.object_id}")


@app.function(
    gpu="H100",
    timeout=3 * 60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def kpa_iterate(sweep0: dict, budget: dict, rounds: int = 5, tag: str = "kpaU", min_gain: float = 0.02) -> None:
    """Knowledge-priced allocation iterated from uniform (src/lib/kpa_iterate.py), all rounds in one container.
    Round k: LP on the curves around round k-1's model -> prune from dense -> eval -> sweep around the new model.
    Every artifact goes to /out/results/<run>/diagnostics, and finished steps are skipped on a restart.
    Stops early when the LP predicts less than `min_gain` nats of fact NLL and the loss budget is already met."""
    import gc
    import json
    import sys
    import time

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(f"{REPO}/src")
    from lib.damage_curves import input_norms, sweep
    from lib.data import get_loaders
    from lib.kpa_iterate import RADII, next_schedule
    from lib.layer_outputs import c4_validation_batches
    from lib.recall_sets import load_facts

    dev, t0 = torch.device("cuda:0"), time.time()
    say = lambda m: print(f"[{(time.time() - t0) / 60:.1f} min] {m}", flush=True)  # noqa: E731
    facts_all = load_facts(f"{REPO}/data/truth/recall_facts.jsonl")
    idx = sweep0["fact_idx"]
    facts = [facts_all[i] for i in idx]
    fit = np.array([f["split"] == "fit" for f in facts])
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
    c4_docs = c4_validation_batches(tok, n_docs=64, seqlen=256)
    wiki_docs = torch.cat([x for x, _ in get_loaders("wikitext2", nsamples=32, seed=1, seqlen=1024, tokenizer=tok)[0]])
    calib = dense = None
    sw = sweep0
    for k in range(1, rounds + 1):
        name = f"wanda-{tag}{k}-pd0.01-llama-3.1-8b"
        out_dir, d = Path("/out", name), Path("/out/results", name, "diagnostics")
        d.mkdir(parents=True, exist_ok=True)
        sf = Path("/out/results/schedules", f"{tag}{k}.json")
        sf.parent.mkdir(parents=True, exist_ok=True)
        if not sf.exists():
            # x2 on over-pruning only for curves around uniform, as in the earlier round 1
            attn, mlp, info = next_schedule(sw, fit, budget, RADII[min(k, len(RADII)) - 1], 2.0 if k == 1 else 1.0)
            say(f"round {k} LP: {json.dumps(info)}")
            b = sw["rows"][0]
            if k > 1 and info["predicted"]["fact"] > -min_gain and all(v > -5e-4 for v in info["needed"].values()):
                say(f"converged before round {k}: predicted gain below {min_gain} nats, budget met")
                break
            sf.write_text(json.dumps({"method": f"knowledge-priced allocation iterated from uniform, round {k}",
                                      "base": "wanda" if k == 1 else f"{tag}{k - 1}", "budget": budget,
                                      "base_losses": {x: b[x] for x in ("c4_loss", "wiki_loss")}, **info,
                                      "attn": attn, "mlp": mlp}, indent=1))
            out_vol.commit()
        done = out_dir / "log_wanda.txt"
        if not (done.exists() and (out_dir / "PRUNED").exists()):
            prune.local(prune_method="wanda", layer_schedule="file", schedule_file=str(sf), upload=False)
            (out_dir / "PRUNED").write_text("ok")
            out_vol.commit()
            say(f"round {k} pruned: {done.read_text().splitlines()[-1]}")
        if not (d / "schedule_eval.json").exists():
            r = schedule_eval.local([str(out_dir)], save=True)[0]
            ok = np.array(r["ranks"])[idx] == 0
            say(f"round {k} eval: recall {ok.mean():.4f} (test subjects {ok[~fit].mean():.4f})  "
                f"C4 {r['c4_loss']:.4f}  wiki ppl {r['wikitext_ppl']:.3f}")
            gc.collect()
            torch.cuda.empty_cache()
        if k == rounds:
            break
        if not (d / "damage_curves.json").exists():
            if calib is None:
                calib, _ = get_loaders("c4", nsamples=128, seed=0, seqlen=2048, tokenizer=tok)
            dense = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(dev).eval()
            pruned = AutoModelForCausalLM.from_pretrained(str(out_dir), torch_dtype=torch.float16).to(dev).eval()
            pruned.seqlen = 2048
            sc = json.loads(sf.read_text())
            rad = RADII[min(k + 1, len(RADII)) - 1]  # measure exactly at the next round's trust boundary
            rows = sweep(pruned, dense, tok, facts, c4_docs, wiki_docs, dev, input_norms(pruned, calib, dev),
                         base={"attn": sc["attn"], "mlp": sc["mlp"]}, offsets=(-rad, rad))
            (d / "damage_curves.json").write_text(json.dumps({"fact_idx": idx, "rows": rows}))
            out_vol.commit()
            del dense, pruned
            gc.collect()
            torch.cuda.empty_cache()
            b = rows[0]
            say(f"round {k} curves: base fact NLL fit {np.mean(np.array(b['fact_nll'])[fit]):.4f} "
                f"C4 {b['c4_loss']:.4f} wiki-train {b['wiki_loss']:.4f}")
        sw = json.loads((d / "damage_curves.json").read_text())
    say("done")


@app.local_entrypoint()
def kpa_iterate_spawn(rounds: int = 5, tag: str = "kpaU"):
    """Fire and forget; safe to close the laptop:

        modal run --detach runner.py::kpa_iterate_spawn
    """
    import json

    load = lambda n: json.loads((Path("results") / n / "diagnostics" / "damage_curves.json").read_text())  # noqa: E731
    sweep0 = load("wanda-pd0.01-llama-3.1-8b")
    owl = load("wanda-owl-pd0.01-llama-3.1-8b")["rows"][0]
    budget = {k: owl[k] for k in ("c4_loss", "wiki_loss")}  # the loss level to match, not a starting point
    print(f"budget {budget}; spawned {kpa_iterate.spawn(sweep0, budget, rounds, tag).object_id}")


@app.function(
    gpu="H100",
    timeout=60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def kpa_match(budget: dict, margins: list, base: str = "kpaU4", recheck: list = ()) -> None:
    """Matched-perplexity points for the from-uniform iteration: one more LP step (+-0.05) around `base` with
    the loss budget tightened by each margin (nats), then prune + eval. `recheck`: models already on the
    volume whose recall, C4 loss and WikiText-2 perplexity are measured again in the current image."""
    import json
    import sys

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(f"{REPO}/src")
    from lib.eval import eval_ppl
    from lib.kpa_iterate import next_schedule
    from lib.recall_sets import load_facts

    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
    again = {}
    for m in recheck:
        r = schedule_eval.local([f"/out/{m}"])[0] if Path("/out", m, "layer_ratios.json").exists() else {}
        model = AutoModelForCausalLM.from_pretrained(f"/out/{m}", torch_dtype=torch.float16).to(dev).eval()
        model.seqlen = 2048
        again[m] = {"ppl_logged": r.get("wikitext_ppl"), "ppl_now": float(eval_ppl(None, model, tok, dev)),
                    "c4_loss": r.get("c4_loss"), "ranks": r.get("ranks")}
        print("recheck", m, {k: v for k, v in again[m].items() if k != "ranks"}, flush=True)
        del model
        torch.cuda.empty_cache()
        Path("/out/results/recheck.json").write_text(json.dumps(again))
        out_vol.commit()
    sw = json.loads(Path(f"/out/results/wanda-{base}-pd0.01-llama-3.1-8b/diagnostics/damage_curves.json").read_text())
    facts = load_facts(f"{REPO}/data/truth/recall_facts.jsonl")
    fit = np.array([facts[i]["split"] == "fit" for i in sw["fact_idx"]])
    for mg in margins:
        attn, mlp, info = next_schedule(sw, fit, {k: v - mg for k, v in budget.items()}, 0.05, 1.0)
        sf = Path("/out/results/schedules", f"{base}m{round(mg * 1000)}.json")
        sf.write_text(json.dumps({"method": f"one LP step around {base}, loss budget tightened by {mg} nats",
                                  "base": base, "budget": budget, "margin": mg, **info, "attn": attn, "mlp": mlp}, indent=1))
        prune.local(prune_method="wanda", layer_schedule="file", schedule_file=str(sf), upload=False)
        r = schedule_eval.local([f"/out/wanda-{sf.stem}-pd0.01-llama-3.1-8b"], save=True)[0]
        print(f"margin {mg}: C4 {r['c4_loss']:.4f} ppl {r['wikitext_ppl']:.3f}", flush=True)
        torch.cuda.empty_cache()
    print("match done", flush=True)


@app.local_entrypoint()
def kpa_match_spawn(margins: str = "0.004,0.008,0.012", base: str = "kpaU4"):
    """modal run --detach runner.py::kpa_match_spawn"""
    import json

    p = Path("results/wanda-owl-pd0.01-llama-3.1-8b/diagnostics/damage_curves.json")
    owl = json.loads(p.read_text())["rows"][0]
    c = kpa_match.spawn({k: owl[k] for k in ("c4_loss", "wiki_loss")}, [float(m) for m in margins.split(",")], base,
                        [f"wanda-{t}pd0.01-llama-3.1-8b" for t in ("", "owl-", "kpa2r10-")])
    print(f"spawned {c.object_id}")


@app.function(
    gpu="H100",
    timeout=45 * 60,  # spending cap; finished steps are skipped on a rerun
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/out": out_vol},
)
def kpa_mixed(sweep0: dict, budget: dict, max_ppl: float, rounds: int = 4, tag: str = "kpaM",
              margins: tuple = (0, 4, 8, 12, 16, 20), n_trivia: int = 2000, n_nq: int = 4000) -> dict:
    """kpa_iterate with a mixed-format fact objective: CounterFact (fit subjects), TriviaQA-train and
    NQ-train answer NLL, each divided by its own uniform-to-dense gap (fixed over rounds), equal weights.
    After `rounds` rounds, one more step around the last round with the loss budget tightened by each margin
    (thousandths of a nat) in turn, stopping at the first with WikiText-2 perplexity <= max_ppl. That model is
    the final one (chosen before any benchmark is run) and its benchmarks are spawned here.
    Finished steps are on the volume and skipped on a restart."""
    import gc
    import json
    import sys
    import time

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(f"{REPO}/src")
    from lib.allocate import curves, predict
    from lib.damage_curves import input_norms, sweep
    from lib.data import get_loaders
    from lib.kpa_iterate import QA_TASKS, RADII, merge_qa, mixed_fact_fn, next_schedule, source_means
    from lib.layer_outputs import c4_validation_batches
    from lib.qa_sets import answer_nll, dense_known, load_items
    from lib.recall_sets import final_ranks, load_facts
    from lib.weight_mix import c4_loss

    dev, t0 = torch.device("cuda:0"), time.time()
    say = lambda m: print(f"[{(time.time() - t0) / 60:.1f} min] {m}", flush=True)  # noqa: E731
    facts_all = load_facts(f"{REPO}/data/truth/recall_facts.jsonl")
    idx = sweep0["fact_idx"]
    facts = [facts_all[i] for i in idx]
    fit = np.array([f["split"] == "fit" for f in facts])
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
    c4_docs = c4_validation_batches(tok, n_docs=64, seqlen=256)
    wiki_docs = torch.cat([x for x, _ in get_loaders("wikitext2", nsamples=32, seed=1, seqlen=1024, tokenizer=tok)[0]])
    calib, _ = get_loaders("c4", nsamples=128, seed=0, seqlen=2048, tokenizer=tok)
    load = lambda m: AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.float16).to(dev).eval()  # noqa: E731

    def free():
        gc.collect()
        torch.cuda.empty_cache()

    def qa_scores(model):
        return {f"{t}_nll": [round(v, 4) for v in answer_nll(model, tok, [it["prompt"] for it in by[t]],
                                                              [it["answer"] for it in by[t]], dev)] for t in QA_TASKS}

    # QA curves around uniform, at the levels of the existing CounterFact/C4/WikiText sweep
    uni = "wanda-pd0.01-llama-3.1-8b"
    qf = Path("/out/results", uni, "diagnostics", "qa_damage_curves.json")
    if qf.exists():
        qa = json.loads(qf.read_text())
        by = {t: [it for it in qa["items"] if it["task"] == t] for t in QA_TASKS}
    else:
        dense = load(MODEL_ID)
        kept = dense_known(dense, tok, load_items("triviaqa", n_trivia, seed=0) + load_items("nq_open", n_nq, seed=0), dev)
        by = {t: [it for it in kept if it["task"] == t] for t in QA_TASKS}
        say(f"dense-known QA items: { {t: len(v) for t, v in by.items()} }")
        _, p = final_ranks(dense, tok, facts, dev)
        pruned = load(f"/out/{uni}")
        pruned.seqlen = 2048
        # the existing uniform curves must still hold in this image
        _, pu = final_ranks(pruned, tok, facts, dev)
        now = (float(np.mean(-np.log(np.clip(pu, 1e-12, None)))), c4_loss(pruned, c4_docs, dev))
        ref = (float(np.mean(sweep0["rows"][0]["fact_nll"])), sweep0["rows"][0]["c4_loss"])
        say(f"uniform fact NLL, C4 loss: now {now}, in the saved sweep {ref}")
        assert max(abs(a - b) for a, b in zip(now, ref)) < 0.01, "uniform model no longer matches its saved curves"
        levels = tuple(sorted({r["s"] for r in sweep0["rows"][1:]}))
        rows = sweep(pruned, dense, tok, None, None, None, dev, input_norms(pruned, calib, dev), levels=levels,
                     score_fn=qa_scores)
        qa = {"items": kept, "dense_fact_nll": (-np.log(np.clip(p, 1e-12, None))).round(4).tolist(),
              "rows": rows, "fact_idx": idx}
        qf.parent.mkdir(parents=True, exist_ok=True)
        qf.write_text(json.dumps(qa))
        out_vol.commit()
        del dense, pruned
        free()
        say("QA curves around uniform done")
    sw = merge_qa(sweep0, qa["rows"])
    dense_nll = {"cf": float(np.mean(np.array(qa["dense_fact_nll"])[fit])),
                 **{t: float(np.mean([it["dense_nll"] for it in by[t]])) for t in QA_TASKS}}
    gap = {s: v - dense_nll[s] for s, v in source_means(sw["rows"][0], fit).items()}
    say(f"uniform-to-dense gap per source: {gap}")
    assert min(gap.values()) > 0
    fact_fn = mixed_fact_fn(fit, gap)
    status = lambda r: " ".join(f"{s} {(v - dense_nll[s]) / gap[s]:.3f}" for s, v in source_means(r, fit).items())  # noqa: E731

    steps = [(f"{tag}{k}", k, 0) for k in range(1, rounds + 1)] + [(f"{tag}{rounds}m{m}", rounds + 1, m) for m in margins]
    evals, final = {}, None
    for stem, k, mg in steps:
        name = f"wanda-{stem}-pd0.01-llama-3.1-8b"
        out_dir, d = Path("/out", name), Path("/out/results", name, "diagnostics")
        d.mkdir(parents=True, exist_ok=True)
        sf = Path("/out/results/schedules", f"{stem}.json")
        sf.parent.mkdir(parents=True, exist_ok=True)
        if not sf.exists():
            attn, mlp, info = next_schedule(sw, None, {x: v - mg / 1000 for x, v in budget.items()},
                                            RADII[min(k, len(RADII)) - 1], 2.0 if k == 1 else 1.0, fact_fn=fact_fn)
            info["predicted_by_source"] = {
                s: predict(curves(sw, fact_fn=lambda r, s=s: source_means(r, fit)[s] / gap[s]), attn, mlp)["fact"] for s in gap}
            say(f"{stem} LP: {json.dumps(info)}")
            sf.write_text(json.dumps({"method": f"knowledge-priced allocation, mixed formats, iterated from uniform: {stem}",
                                      "base": "wanda" if k == 1 else f"{tag}{k - 1}", "budget": budget, "margin": mg / 1000,
                                      "gap": gap, "base_share_of_gap": {s: (v - dense_nll[s]) / gap[s] for s, v in
                                                                        source_means(sw["rows"][0], fit).items()},
                                      **info, "attn": attn, "mlp": mlp}, indent=1))
            out_vol.commit()
        if not (out_dir / "PRUNED").exists():
            prune.local(prune_method="wanda", layer_schedule="file", schedule_file=str(sf), upload=False)
            (out_dir / "PRUNED").write_text("ok")
            out_vol.commit()
        if not (d / "schedule_eval.json").exists():
            schedule_eval.local([str(out_dir)], save=True)
            free()
        r = evals[stem] = json.loads((d / "schedule_eval.json").read_text())
        ok = np.array(r["ranks"])[idx] == 0
        say(f"{stem} eval: recall {ok.mean():.4f} (test subjects {ok[~fit].mean():.4f})  C4 {r['c4_loss']:.4f}  "
            f"wiki ppl {r['wikitext_ppl']:.3f}")
        if k > rounds:
            final = stem
            if r["wikitext_ppl"] <= max_ppl:
                break
            continue
        cf = d / "damage_curves.json"
        if not cf.exists():
            dense, pruned = load(MODEL_ID), load(str(out_dir))
            pruned.seqlen = 2048
            sc = json.loads(sf.read_text())
            rad = RADII[min(k + 1, len(RADII)) - 1]  # measure exactly at the next step's trust boundary
            rows = sweep(pruned, dense, tok, facts, c4_docs, wiki_docs, dev, input_norms(pruned, calib, dev),
                         base={"attn": sc["attn"], "mlp": sc["mlp"]}, offsets=(-rad, rad), extra_fn=qa_scores)
            cf.write_text(json.dumps({"fact_idx": idx, "rows": rows}))
            out_vol.commit()
            del dense, pruned
            free()
        sw = json.loads(cf.read_text())
        b = sw["rows"][0]
        say(f"{stem} curves: share of uniform gap left: {status(b)}  C4 {b['c4_loss']:.4f} wiki-train {b['wiki_loss']:.4f}")
    matched = evals[final]["wikitext_ppl"] <= max_ppl
    say(f"final {final}, perplexity {evals[final]['wikitext_ppl']:.3f}, at or below {max_ppl}: {matched}")
    out_vol.commit()
    # all suites one after another in one container, so the run never needs more than one GPU for long
    calls = {"all": bench_eval.spawn(f"/out/wanda-{final}-pd0.01-llama-3.1-8b").object_id}
    return {"final": final, "matched": matched, "bench_calls": calls, "evals": evals,
            "schedules": {s: json.loads(Path("/out/results/schedules", f"{s}.json").read_text()) for s in evals}}


@app.local_entrypoint()
def kpa_mixed_run(rounds: int = 4, tag: str = "kpaM"):
    """Mixed-format rounds from uniform, then benchmarks of the final model; saves everything locally.

        modal run --detach runner.py::kpa_mixed_run      # keeps running if the client disconnects
    """
    import json

    load = lambda n: json.loads((Path("results") / n / "diagnostics" / "damage_curves.json").read_text())  # noqa: E731
    owl = load("wanda-owl-pd0.01-llama-3.1-8b")["rows"][0]
    owl_ppl = next(r["wikitext_ppl"] for r in json.loads(Path("results/layer_schedules.json").read_text())
                   if r["name"] == "wanda-owl-pd0.01-llama-3.1-8b")
    res = kpa_mixed.remote(load("wanda-pd0.01-llama-3.1-8b"), {k: owl[k] for k in ("c4_loss", "wiki_loss")}, owl_ppl,
                           rounds, tag)
    for stem, e in res["evals"].items():
        out = Path("results") / f"wanda-{stem}-pd0.01-llama-3.1-8b" / "diagnostics" / "schedule_eval.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(e))
        Path("data/schedules", f"{stem}.json").write_text(json.dumps(res["schedules"][stem], indent=1))
    print(f"final {res['final']} (perplexity matched: {res['matched']}); benchmarks {res['bench_calls']}")
    name = f"wanda-{res['final']}-pd0.01-llama-3.1-8b"
    for suite, cid in res["bench_calls"].items():
        files = modal.FunctionCall.from_id(cid).get()
        for rel, data in files.items():
            dest = Path("results") / name / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        print(f"{name}: {suite} saved")


@app.function(cpu=1, timeout=600, volumes={"/out": out_vol})
def read_out(path: str) -> bytes:
    """Gzipped bytes of a file on the output volume (avoids the blob-store download path)."""
    import gzip
    out_vol.reload()
    return gzip.compress(open(path, "rb").read(), 9)


@app.local_entrypoint()
def fetch(path: str, dest: str):
    import gzip
    data = gzip.decompress(read_out.remote(path))
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    Path(dest).write_bytes(data)
    print(f"wrote {dest} ({len(data)} bytes)")
