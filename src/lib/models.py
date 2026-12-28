"""Models for the one-GPU scripts (scripts/kpa_local.py, scripts/bench_local.py): Hugging Face id and precision."""
MODELS = {
    "llama-3.1-8b": dict(hf="meta-llama/Meta-Llama-3.1-8B-Instruct", dtype="float16"),
    "qwen3-0.6b": dict(hf="Qwen/Qwen3-0.6B", dtype="bfloat16"),
    "qwen3-1.7b": dict(hf="Qwen/Qwen3-1.7B", dtype="bfloat16"),
    "qwen3-8b": dict(hf="Qwen/Qwen3-8B", dtype="bfloat16"),
    "qwen3-14b": dict(hf="Qwen/Qwen3-14B", dtype="bfloat16"),
}


def run_name(method, stem, short):
    return f"{method}-pd0.01-{short}" if stem == "uniform" else f"{method}-{stem}-pd0.01-{short}"
