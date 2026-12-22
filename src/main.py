import argparse
import os 
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from importlib.metadata import version

from lib.prune import prune_wanda, prune_magnitude, prune_sparsegpt, prune_hall, prune_ablate, check_sparsity, find_layers
from lib.eval import eval_ppl, eval_zero_shot

print('torch', version('torch'))
print('transformers', version('transformers'))
print('accelerate', version('accelerate'))
print('# of gpus: ', torch.cuda.device_count())

def get_llm(model_name, cache_dir="llm_weights", dtype="float16"):
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        torch_dtype=getattr(torch, dtype),
        cache_dir=cache_dir, 
        low_cpu_mem_usage=True, 
        device_map="auto"
    )

    model.seqlen = model.config.max_position_embeddings 
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, help='LLaMA model')
    parser.add_argument('--seed', type=int, default=0, help='Seed for sampling the calibration data.')
    parser.add_argument('--nsamples', type=int, default=128, help='Number of calibration samples.')
    parser.add_argument('--sparsity_ratio', type=float, default=0, help='Sparsity level')
    parser.add_argument("--sparsity_type", type=str, choices=["unstructured", "4:8", "2:4"])
    parser.add_argument("--prune_method", type=str, choices=["magnitude", "wanda", "sparsegpt", "hallprune", 
                        "ablate_mag_seq", "ablate_wanda_seq", "ablate_mag_iter", "ablate_wanda_iter", "search"])
    parser.add_argument("--cache_dir", default="llm_weights", type=str )
    parser.add_argument('--dtype', default='float16', choices=['float16', 'bfloat16'], help='Weight precision (bfloat16 for Qwen3).')
    parser.add_argument('--use_variant', action="store_true", help="whether to use the wanda variant described in the appendix")
    parser.add_argument('--save', type=str, default=None, help='Path to save results.')
    parser.add_argument('--save_model', type=str, default=None, help='Path to save the pruned model.')

    parser.add_argument('--percdamp', type=float, default=0.01, help='SparseGPT/HallPrune damping, as a fraction of mean(diag(H)) before any penalty.')
    parser.add_argument('--hall_alpha', type=float, default=1.0, help='HallPrune penalty strength.')
    parser.add_argument('--hall_alpha_scale', type=str, default="mean_diag", choices=["mean_diag", "trace"],
                        help='What hall_alpha is relative to. "trace" with alpha=50 reproduces the original runs.')
    parser.add_argument('--hall_direction', type=str, default="probe", choices=["probe", "random", "contrast", "contrast_random"],
                        help='"probe": rank-1 TruthfulQA probe. "random": random unit vector (control). '
                             '"contrast": rank-k contrastive truth subspace from CounterFact quads. '
                             '"contrast_random": random subspace with the same rank and spectrum (control).')
    parser.add_argument('--hall_direction_seed', type=int, default=0, help='Seed for --hall_direction random.')
    parser.add_argument('--contrast_file', type=str, default=None,
                        help='Quads built by scripts/build_truth_data.py (default: data/truth/counterfact_quads.jsonl).')
    parser.add_argument('--contrast_nquads', type=int, default=1024, help='Number of known quads used for the truth subspace.')
    parser.add_argument('--contrast_rank', type=int, default=64, help='Top-k eigenvectors kept (0 = all positive ones).')
    parser.add_argument('--contrast_control_weight', type=float, default=1.0,
                        help='beta in E[tt^T] - beta*E[oo^T]; 0 disables the object-identity control.')
    parser.add_argument('--contrast_quads_per_batch', type=int, default=16, help='Quads per forward batch (4 statements each).')
    parser.add_argument('--contrast_no_filter', action='store_true',
                        help='Skip the dense-model filter that keeps only facts the model gets right.')
    parser.add_argument('--contrast_tail', type=int, default=1,
                        help='Measure contrasts at the last N token positions (1 = last token only; >1 also '
                             'covers the object tokens, where attention reads the fact).')
    parser.add_argument('--probe_nsamples', type=int, default=100, help='Number of TruthfulQA pairs used to extract probes (from data/probe_split.json).')

    parser.add_argument('--layer_schedule', type=str, default="uniform",
                        choices=["uniform", "owl", "alpha", "early_step", "file"],
                        help='Per-layer sparsity allocation (lib/layer_schedule.py), averaging to --sparsity_ratio. '
                             'Used by wanda and sparsegpt.')
    parser.add_argument('--schedule_file', type=str, default=None,
                        help='--layer_schedule file: JSON with per-layer "attn" and "mlp" sparsity lists.')
    parser.add_argument('--owl_m', type=float, default=5.0, help='OWL outlier threshold M (x layer mean score).')
    parser.add_argument('--owl_lambda', type=float, default=0.08, help='OWL max deviation from the target sparsity.')
    parser.add_argument('--alpha_eps', type=float, default=0.3, help='AlphaPruning epsilon.')
    parser.add_argument('--early_layers', type=int, default=8, help='early_step: number of protected layers.')
    parser.add_argument('--early_sparsity', type=float, default=0.35, help='early_step: sparsity of the protected layers.')

    parser.add_argument("--eval_zero_shot", action="store_true")
    args = parser.parse_args()

    # Setting seeds for reproducibility
    np.random.seed(args.seed)
    torch.random.manual_seed(args.seed)

    # Handling n:m sparsity
    prune_n, prune_m = 0, 0
    if args.sparsity_type != "unstructured":
        assert args.sparsity_ratio == 0.5, "sparsity ratio must be 0.5 for structured N:M sparsity"
        prune_n, prune_m = map(int, args.sparsity_type.split(":"))

    model_name = args.model.split("/")[-1]
    print(f"loading llm model {args.model}")
    model = get_llm(args.model, args.cache_dir, args.dtype)
    model.eval(); model.seqlen = 2048
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)

    device = torch.device("cuda:0")
    if "30b" in args.model or "65b" in args.model: # for 30b and 65b we use device_map to load onto multiple A6000 GPUs, thus the processing here.
        device = model.hf_device_map["lm_head"]
    print("use device ", device)

    args.layer_ratios = None
    args.matrix_ratios = None
    if args.sparsity_ratio != 0 and args.layer_schedule == "file":
        import json
        assert args.prune_method in ("wanda", "sparsegpt"), "schedules are wired into wanda and sparsegpt only"
        sched = json.load(open(args.schedule_file))
        args.matrix_ratios = {"attn": sched["attn"], "mlp": sched["mlp"]}
        print("attn sparsities: " + " ".join(f"{r:.2f}" for r in sched["attn"]))
        print("mlp sparsities:  " + " ".join(f"{r:.2f}" for r in sched["mlp"]))
        if args.save:
            os.makedirs(args.save, exist_ok=True)
            with open(os.path.join(args.save, "layer_ratios.json"), "w") as f:
                json.dump({"schedule": "file", "source": args.schedule_file, **sched}, f, indent=1)
    elif args.sparsity_ratio != 0 and args.layer_schedule != "uniform":
        assert args.prune_method in ("wanda", "sparsegpt"), "layer schedules are wired into wanda and sparsegpt only"
        import json
        from lib.layer_schedule import compute
        args.layer_ratios, info = compute(args.layer_schedule, model, tokenizer, device, args.sparsity_ratio,
                                          nsamples=args.nsamples, seed=args.seed, owl_m=args.owl_m,
                                          owl_lambda=args.owl_lambda, alpha_eps=args.alpha_eps,
                                          early_layers=args.early_layers, early_sparsity=args.early_sparsity)
        print(f"{args.layer_schedule} layer sparsities: " + " ".join(f"{r:.3f}" for r in args.layer_ratios))
        if args.save:
            os.makedirs(args.save, exist_ok=True)
            with open(os.path.join(args.save, "layer_ratios.json"), "w") as f:
                json.dump({"schedule": args.layer_schedule, "ratios": args.layer_ratios, **info}, f, indent=1)

    if args.sparsity_ratio != 0:
        print("pruning starts")
        if args.prune_method == "wanda":
            prune_wanda(args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m)
        elif args.prune_method == "magnitude":
            prune_magnitude(args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m)
        elif args.prune_method == "sparsegpt":
            prune_sparsegpt(args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m)
        elif args.prune_method == "hallprune":
            prune_hall(args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m)
        elif "ablate" in args.prune_method:
            prune_ablate(args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m)

    ################################################################
    print("*"*30)
    sparsity_ratio = check_sparsity(model)
    print(f"sparsity sanity check {sparsity_ratio:.4f}")
    print("*"*30)
    ################################################################
    ppl_test = eval_ppl(args, model, tokenizer, device)
    print(f"wikitext perplexity {ppl_test}")

    if args.save is not None:
        if not os.path.exists(args.save):
            os.makedirs(args.save)
    save_filepath = os.path.join(args.save, f"log_{args.prune_method}.txt")
    with open(save_filepath, "w") as f:
        print("method\tactual_sparsity\tppl_test", file=f, flush=True)
        print(f"{args.prune_method}\t{sparsity_ratio:.4f}\t{ppl_test:.4f}", file=f, flush=True)

    if args.eval_zero_shot:
        accelerate=False
        if "30b" in args.model or "65b" in args.model or "70b" in args.model:
            accelerate=True

        task_list = ["boolq", "rte","hellaswag","winogrande", "arc_easy","arc_challenge", "openbookqa"]
        num_shot = 0
        results = eval_zero_shot(args.model, model, tokenizer, task_list, num_shot, accelerate)
        print("********************************")
        print("zero_shot evaluation results")
        print(results)

    if args.save_model:
        model.save_pretrained(args.save_model)
        tokenizer.save_pretrained(args.save_model)

if __name__ == '__main__':
    main()