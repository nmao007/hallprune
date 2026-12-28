"""Benchmarks for models saved by scripts/sparsegpt_transfer.py or scripts/kpa_local.py, on one machine, without Modal.

Same lm-eval tasks, shots, limits and seed as BENCH_SUITE in runner.py: seven zero-shot tasks and MMLU (0-shot),
NQ-open (1-shot) and the first 5,000 TriviaQA questions (1-shot). Suites run one at a time, each on every model
before the next suite starts, so stopping early still leaves complete comparisons.

    python scripts/bench_local.py --smoke                     # tiny random models from the transfer smoke test
    python scripts/bench_local.py                             # everything, one GPU
    python scripts/bench_local.py --only zeroshot             # zero-shot tasks and MMLU only
    python scripts/bench_local.py --report                    # print the tables again
    python scripts/bench_local.py --report --method wanda     # the same tables for the saved Wanda runs
    python scripts/bench_local.py --method wanda --model qwen3-8b --schedules owl,<final>,uniform,dense   # another model

Safe to re-run: finished (model, suite) pairs are skipped.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lib import models as M  # noqa: E402

ZEROSHOT = ["boolq", "rte", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa"]
NORMED = {"hellaswag", "arc_easy", "arc_challenge", "openbookqa"}  # scored with length-normalized accuracy
# Keep in sync with BENCH_SUITE in runner.py: name -> (tasks, shots, limit)
SUITES = {
    "zeroshot": (",".join(ZEROSHOT + ["mmlu"]), 0, None),
    "nq_open": ("nq_open", 1, None),
    "triviaqa": ("triviaqa", 1, 5000),
}
T0 = time.time()


def say(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def run_name(stem):
    if stem == "dense":  # folder names used by the earlier runs
        return "Meta-Llama-3.1-8B-Instruct" if CFG.model == "llama-3.1-8b" else CFG.model
    return M.run_name(CFG.method, stem, CFG.model)


def model_path(stem):
    return CFG.hf if stem == "dense" else CFG.out / run_name(stem)


def newest(d, pattern):
    files = sorted(d.rglob(pattern), key=lambda p: p.name) if d.exists() else []
    return files[-1] if files else None


def saved(stem, suite):
    """Folder that holds the finished results of one model and suite."""
    return CFG.results / run_name(stem) / "bench_results" / suite


def per_question(raw):
    """{task: {doc_id: 0/1}} for the multiple-choice tasks, to compare models question by question."""
    out = {}
    for f in sorted(raw.rglob("samples_*.jsonl")):
        task = f.name[len("samples_"):].rsplit("_", 1)[0]
        key = "acc_norm" if task in NORMED else "acc"
        out[task] = {str(r["doc_id"]): int(r[key]) for r in map(json.loads, open(f))}
    return out


def run(stem, suite):
    if newest(saved(stem, suite), "results_*.json"):
        say(f"{stem} {suite}: already done, skipping")
        return True
    tasks, shots, limit = SUITES[suite]
    limit = CFG.limit or limit
    raw = CFG.out / "bench_raw" / run_name(stem) / suite
    shutil.rmtree(raw, ignore_errors=True)  # leftovers of an interrupted run
    cmd = [sys.executable, "-m", "lm_eval", "--model", "hf",
           "--model_args", f"pretrained={model_path(stem)},dtype={CFG.dtype}",
           "--tasks", tasks, "--num_fewshot", str(shots), "--device", CFG.device, "--batch_size", CFG.batch,
           "--output_path", str(raw), "--seed", "0", "--log_samples"]
    if limit:
        cmd += ["--limit", str(limit)]
    say(f"{stem} {suite}: starting ({shots}-shot, limit {limit})")
    t = time.time()
    try:
        code = subprocess.run(cmd, cwd=ROOT, timeout=CFG.job_minutes * 60).returncode
    except subprocess.TimeoutExpired:
        code = f"over {CFG.job_minutes} minutes"
    res = newest(raw, "results_*.json")
    if code or res is None:
        say(f"{stem} {suite}: FAILED ({code})")
        return False
    tmp = saved(stem, suite).with_name(suite + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    shutil.copy(res, tmp)
    if suite == "zeroshot":  # the raw samples are large; keep only right or wrong per question
        (tmp / "per_question.json").write_text(json.dumps(per_question(raw)))
    else:
        shutil.copy(newest(raw, "samples_*.jsonl"), tmp)
    shutil.rmtree(saved(stem, suite), ignore_errors=True)
    tmp.replace(saved(stem, suite))
    say(f"{stem} {suite}: finished in {(time.time() - t) / 60:.1f} min")
    return True


def scores(stem):
    """Accuracy in percent on every finished task, and right/wrong per question where it was kept."""
    acc, right = {}, {}
    f = newest(saved(stem, "zeroshot"), "results_*.json")
    if f:
        r = json.loads(f.read_text())["results"]
        for t in ZEROSHOT + ["mmlu"]:
            acc[t] = 100 * r[t]["acc_norm,none" if t in NORMED else "acc,none"]
        acc["zero-shot avg"] = sum(acc[t] for t in ZEROSHOT) / len(ZEROSHOT)
        q = saved(stem, "zeroshot") / "per_question.json"
        if q.exists():
            q = json.loads(q.read_text())
            right.update({t: q[t] for t in ZEROSHOT})
            right["mmlu"] = {f"{t}/{i}": v for t, d in q.items() if t.startswith("mmlu") for i, v in d.items()}
    for t in ("nq_open", "triviaqa"):
        f = newest(saved(stem, t), f"samples_{t}_*.jsonl")
        if f:
            right[t] = {str(r["doc_id"]): int(r["exact_match"]) for r in map(json.loads, open(f))}
            acc[t] = 100 * sum(right[t].values()) / len(right[t])
    return acc, right


def report(stems):
    S = {s: scores(s) for s in stems}
    S = {s: v for s, v in S.items() if v[0]}
    if not S:
        return print("no results yet")
    print(f"\n{CFG.model}, {CFG.method} at 50%" + ("   [SMOKE TEST: these scores mean nothing]" if CFG.smoke else ""))
    print(f"{'task':14s}" + "".join(f"{s:>11s}" for s in S))
    for t in ["mmlu", "zero-shot avg", "nq_open", "triviaqa"] + ZEROSHOT:
        if any(t in a for a, _ in S.values()):
            print(f"{t:14s}" + "".join(f"{a[t]:11.2f}" if t in a else f"{'-':>11s}" for a, _ in S.values()))
    if CFG.ref not in S:
        return
    for s in S:
        if s in (CFG.ref, "uniform", "owl", "dense"):
            continue
        print(f"\n{s} vs {CFG.ref}, question by question")
        for t in ["mmlu", "nq_open", "triviaqa"] + ZEROSHOT:
            a, b = S[s][1].get(t), S[CFG.ref][1].get(t)
            if a and b:
                assert a.keys() == b.keys(), f"{t}: the two models saw different questions"
                w, l = sum(a[i] > b[i] for i in a), sum(a[i] < b[i] for i in a)
                print(f"  {t:14s} n {len(a):5d}  wins {w:4d}  losses {l:4d}  z {(w - l) / max(w + l, 1) ** .5:5.1f}")


def main():
    global CFG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--schedules", default="owl,kpaU4m12", help="comma list, in run order")
    ap.add_argument("--only", default=",".join(SUITES), help="comma list of zeroshot, nq_open, triviaqa")
    ap.add_argument("--method", default="sparsegpt", choices=["sparsegpt", "wanda"])
    ap.add_argument("--model", default="llama-3.1-8b", choices=["tiny", *M.MODELS])
    ap.add_argument("--ref", default="owl", help="baseline for the question-by-question comparison")
    ap.add_argument("--smoke", action="store_true", help="tiny random models, 2 questions per task; any machine")
    ap.add_argument("--report", action="store_true", help="only print the tables from saved results")
    ap.add_argument("--out", type=Path, default=Path.home() / "hallprune_out", help="where the pruned weights are")
    ap.add_argument("--max-hours", type=float, default=1.5, help="don't start another job after this long")
    ap.add_argument("--job-minutes", type=float, default=40, help="stop a single job after this long")
    CFG = ap.parse_args()
    stems, suites = ([x for x in v.split(",") if x] for v in (CFG.schedules, CFG.only))
    if set(suites) - set(SUITES):
        sys.exit(f"unknown suite in --only: {sorted(set(suites) - set(SUITES))}")
    CFG.results, CFG.limit, CFG.dtype, CFG.device, CFG.batch = ROOT / "results", None, M.MODELS.get(CFG.model, {}).get("dtype"), "cuda:0", "auto"
    if CFG.smoke:  # fp32: a random model's flat fp16 probabilities overflow on a CPU
        CFG.out = CFG.out / "smoke"
        CFG.results, CFG.limit, CFG.dtype, CFG.device, CFG.batch = CFG.out / "results", 2, "float32", "cpu", "8"
    CFG.hf = CFG.out / "tiny-qwen3" if CFG.model == "tiny" else M.MODELS[CFG.model]["hf"]
    if CFG.model == "tiny" and not CFG.smoke:
        sys.exit("--model tiny is only for --smoke")
    if CFG.report:
        return report(stems)

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")  # HF_TOKEN, passed on to lm_eval
    if not CFG.smoke:
        import torch
        if not torch.cuda.is_available():
            sys.exit("No GPU found. Use --smoke to test on a CPU.")
    for s in stems:
        if s != "dense" and not (CFG.out / run_name(s) / "COMPLETE").exists():
            sys.exit(f"no finished model at {CFG.out / run_name(s)}; prune it first")
    failed = []
    for suite in suites:
        for s in stems:
            if time.time() - T0 > CFG.max_hours * 3600:
                say(f"over --max-hours {CFG.max_hours}, stopping here; run again to continue")
                return report(stems)
            if not run(s, suite):
                failed.append(f"{s} {suite}")
    report(stems)
    if failed:
        sys.exit("FAILED: " + ", ".join(failed))


if __name__ == "__main__":
    main()
