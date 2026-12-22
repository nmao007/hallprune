# Knowledge-priced sparsity allocation for LLM pruning: methodology and results

This document describes a research project on post-training pruning of large language models, from the problem through the diagnosis, the method and the results. It is written to be read on its own.

## Summary

Pruning an LLM to 50% sparsity with standard one-shot methods (Wanda, SparseGPT) barely changes perplexity, but the model forgets about 38% of the facts it used to recall. The project:
1. Measures this loss.
2. Locates where it comes from: early-layer MLPs, through error at subject tokens that compounds downstream.
3. Shows that fixing the per-layer pruning objective doesn't help.
4. Proposes **knowledge-priced allocation**. This sets the sparsity of each attention and MLP block by measuring how much fact damage and how much perplexity damage each block causes, then solving a linear program. The program minimizes fact loss while holding model size and perplexity fixed.

At the same perplexity as OWL, the standard layer-wise allocation baseline, it brings back about twice as many forgotten facts. It also beats OWL on MMLU, TriviaQA and seven zero-shot tasks.

## 0. Setup

- **Model:** Llama-3.1-8B-Instruct, fp16.
- **Pruning:** unstructured, 50% average sparsity. The method uses Wanda; parts of the diagnosis also use SparseGPT.
  - Both are calibrated on 128 C4 training sequences of 2,048 tokens, seed 0.
  - SparseGPT uses damping 0.01.
- **Scope:** only the decoder's linear layers are pruned. Embeddings, norms and the output head stay dense.
- **Units of allocation:** 64 groups, namely the attention block (q, k, v, o projections) and the MLP block (gate, up, down projections) of each of the 32 layers.
  - Sizes: attention 41.9M weights per layer, MLP 176.2M.

Background on the pruning methods:
- **Wanda** scores each weight by |W| times the norm of its input feature, then removes the lowest-scoring weights in each output row. It never updates the remaining weights.
- **SparseGPT** prunes using second-order information and updates the remaining weights to compensate.
- **OWL** sets lower sparsity for layers with more activation outliers.
- **AlphaPruning** sets sparsity from the heavy-tailed shape of each layer's weight spectrum.

## 1. Measuring fact loss: the recall benchmark

- **Facts:** 4,000 CounterFact prompts such as "Mount Wade is located in" → "Antarctica".
  - Kept only where the true and false objects start with different tokens.
  - The target is the first token of the true object, and nearly all objects are a single token.
- **Recall:** a model recalls a fact when the target is its top-1 next-token prediction at the prompt's last token.
- **Dense-known facts:** 987 of the 4,000 are recalled by the unpruned (dense) model.
- **Groups for each pruned model:**
  - *Forgotten:* dense recalls the fact, pruned doesn't. Wanda forgets 377, SparseGPT 361.
  - *Kept:* both recall it. Wanda keeps 610, SparseGPT 626.
- **Split:** facts are split into fit and test halves by subject. Anything fitted on fit facts is tested on entities it never saw.
- **Metrics:**
  - *Recovery* (headline): the share of forgotten facts recalled again.
  - *Collateral damage:* the share of kept facts lost.
  - *Continuous measures:* median target rank, mean target probability, and per-fact negative log-likelihood (NLL) of the target, used for curve fitting.

## 2. Diagnosis: where pruning loses facts

### 2.1 Logit lens
- The hidden state at the prompt's last token after every layer is projected through the final norm and output head, giving the target's rank at each depth.
- **Question:** for forgotten facts, does the answer surface mid-network and then get lost, or never surface at all?
- **Caveat:** the lens is only reliable in the second half of the network.

### 2.2 Weight mixing, which locates the cause
- **Restore:** put dense weights back into some blocks of the pruned model. This tests which blocks are *necessary* to fix the loss.
- **Reverse:** prune only some blocks of the dense model. This tests which blocks are *sufficient* to cause it.
- **Granularities:** blocks of consecutive layers × {attention, MLP, both}; single layers; and a cumulative restore of layers 0..k.
- **Control:** every configuration also records held-out C4 loss (64 validation documents of 256 tokens). Results are normalized to "share of the dense-to-pruned gap closed (or reproduced)" for both facts and C4, so fact damage can be compared with general language-modeling damage.
- **Finding:** early layers cause fact loss out of proportion to their perplexity cost. Fact loss is not just general degradation.

### 2.3 Local vs end-to-end output damage
- **Comparison:** at every layer, attention and MLP outputs are compared between the dense and pruned models (norm ratio, cosine similarity, relative error) in two ways.
  - *End-to-end:* each model runs on its own residual stream, so damage includes everything upstream.
  - *Local:* the pruned block gets the dense model's input, which isolates that block's own pruning error.
- **Positions:** tagged by role (subject tokens, last subject token, other prompt tokens, last prompt token), with C4 tokens as a control.
- **Findings:**
  - Locally, pruned layers 0–3 reconstruct subject tokens only about 15–20% worse than other tokens.
  - End to end, the subject-token residual error at layer 4 is 0.645, against about 0.39 for other tokens.
  - Forgotten and kept facts have the same local error.
- **Conclusion:** the damage propagates and compounds, and per-layer reconstruction error can't predict which facts are lost.
- **Consistency with prior work:** mechanistic work (Geva et al. 2023; Meng et al., ROME) finds that early MLPs build the subject representation ("subject enrichment"), which is consistent with these findings.

### 2.4 Testing fixes to the per-layer objective (negative results)
- **Truth-direction penalties:** these were added to SparseGPT's per-layer objective (its Hessian), using a rank-1 truthfulness probe, contrastive truth subspaces, and an oracle subspace measured on the evaluation statements themselves. None beat plain SparseGPT.
- **Subject-token Hessian:**
  - Setup: H = H_C4 + c·H_subject, where c makes subject tokens a share ρ of the trace, applied to layers 0–7. Calibration subjects are disjoint from the recall facts.
  - Result: recall went from 65.3% to 67.3%, which isn't significant, with about 130 facts flipping in each direction.
- **Conclusion:** changing what each layer optimizes doesn't work. The lever is *how much* each group is pruned, which is sparsity allocation.

## 3. The method: knowledge-priced allocation

The idea is to price each group's sparsity in fact damage and in perplexity damage, then move sparsity from groups where it's expensive for facts to groups where it's cheap, keeping size and perplexity fixed.

### 3.1 Damage curves
For each of the 64 groups, set that group alone to sparsity s while the other 63 stay at the base model, then measure:
- **Fact NLL:** per-fact NLL of the target on the 987 dense-known facts.
- **C4 loss:** the same 64 × 256 held-out validation documents.
- **WikiText loss:** 32 WikiText-2 *training* windows of 1,024 tokens. Reported perplexity uses the WikiText-2 *test* split, which the constraint never sees.

**Nested masks, no re-pruning.** Because Wanda never updates weights, a group at any sparsity is just the dense weights masked by Wanda's per-row ranking, score = |W_dense| · √(mean squared input). The input statistics are re-collected from the base pruned model, so inputs come from pruned upstream layers.
- **Going above the base:** drop the lowest-scoring kept weights in each row.
- **Going below:** restore the highest-scoring pruned weights.
- **Result:** the base point is reproduced exactly and curves are nested. Each measurement point is a mask swap plus a forward pass, about 2 seconds on an H100.

**Levels:**
- **Round 1 (base = uniform 50%):** s ∈ {0.3, 0.6, 0.7}.
- **Round 2 (base = OWL):** each group's OWL sparsity −0.2, +0.1 and +0.2.
- **Total:** 192 configurations per round.

### 3.2 From measurements to curves
- **Relative to base:** each curve is the change from the base model, so it is 0 at the base sparsity.
- **Fit facts only:** fact damage averages the fit-subject facts only. Test-subject facts are held out.
- **Piecewise linear:** curves are interpolated linearly between measured points.
- **Convexified:** slopes are made non-decreasing with pool-adjacent-violators, weighted by segment length.
  - The measurements support this: the median ratio of damage at 70% to damage at 60% is 2.5–2.9, against 2.0 for a straight line.
  - Convexity also smooths noise on the tiny fact effects of late layers.

### 3.3 The optimization

```
minimize    Σ_g F_g(s_g)                               fact NLL (fit-subject facts)
subject to  Σ_g C_g(s_g) ≤ ΔC_target                   C4 loss
            Σ_g W_g(s_g) ≤ ΔW_target                   WikiText-train loss
            Σ_g w_g s_g  = Σ_g w_g s_g^base            same parameter count (w_g = group size)
            max(lo, b_g − r) ≤ s_g ≤ min(hi, b_g + r)  bounds and trust radius r around base b_g
            last layer's MLP pinned at its base sparsity
```

- **Why an LP:** with convex piecewise-linear curves, each group's sparsity is split into segment variables, s_g = lower bound + Σ_k d_gk, with 0 ≤ d_gk ≤ segment length. Every term becomes linear. Convexity guarantees segments fill in order, because later segments are never cheaper. It's solved exactly with the HiGHS LP solver in under a second.
- **Lagrangian reading:** at the optimum, every group that isn't at a bound has the same marginal trade:

  ```
  ∂F_g/∂s + λ_C·∂C_g/∂s + λ_W·∂W_g/∂s = μ·w_g
  ```

  Here λ is the price of perplexity and μ is the price of size. Groups with high fact damage per unit of perplexity damage get less sparsity.
  - Example: going from 50% to 60%, layer 1's MLP costs about 25× more fact NLL than layer 25's MLP, but only about 3× more C4 loss.
- **Why the last layer's MLP is pinned:** its C4 curve is extreme (+0.127 nats at 70%) and would dominate everything else.

### 3.4 Iteration: re-linearizing around a better base
The curves move one group at a time, but the solution moves all 64 at once. Interactions break the additive model when moves are large. For example, protecting early layers cleans the inputs to every later layer, so later layers cost less to prune than their solo curves say.
- **Round 1, around uniform:** the curves got OWL's perplexity effect backwards. They predicted OWL would raise C4 loss by 0.016; in reality it lowered it by 0.015. The target "no worse than OWL's predicted change" was therefore too loose.
  - Bounds [0.4, 0.6]: 45.6% recovery, but perplexity 10.86 against OWL's 10.52.
  - Bounds [0.35, 0.65]: 60.2% recovery, perplexity 11.15.
- **Round 2, around OWL's pruned model:** the curves were re-measured with OWL's model as the base.
  - The constraint becomes ΔC ≤ 0 and ΔW ≤ 0 ("no worse than the base itself"), which needs no prediction.
  - A trust radius r = 0.10 (main result, "kpa2r10") or 0.15 ("kpa2r15") keeps the moves where the curves are accurate.
  - The solver predicted about zero change in C4 and WikiText loss, and that's what happened.

### 3.5 Producing the final model
The solved per-matrix sparsities are passed to standard sequential Wanda, which re-prunes from dense with the same calibration data, each matrix at its assigned sparsity.

## 4. Baselines

| Schedule | How sparsity is set |
|---|---|
| Uniform | 50% everywhere |
| OWL | Outlier ratio per layer (threshold 5 × layer mean Wanda score), max deviation λ = 0.08, so 42–58% per layer |
| AlphaPruning | Heavy-tail exponent of each weight spectrum, ε = 0.3, averaged per layer |
| early_step | Layers 0–7 at 35%, the rest at 55% (a hand-made prior) |

## 5. Results (Wanda, Llama-3.1-8B-Instruct, 50%)

### 5.1 Recall benchmark (CounterFact, 987 dense-known facts)

| Schedule | Recall | Recovery | WikiText-2 ppl | C4 loss |
|---|---|---|---|---|
| Uniform | 61.8% | 0 | 10.72 | 2.786 |
| OWL | 69.0% | 23.6% | 10.52 | 2.771 |
| AlphaPruning | 63.8% | 13.5% | 11.01 | 2.813 |
| early_step | 77.0% | 45.4% | 11.09 | 2.791 |
| **kpa2r10** | **78.5%** | **49.6%** (test subjects 51.1%) | **10.51** | **2.769** |
| kpa2r15 | 80.5% | 54.1% (test subjects 58.3%) | 10.62 | 2.777 |

- kpa2r10 against OWL, fact by fact: 108 facts brought back, 14 lost.
- Held-out subjects do as well as fit subjects, so the method isn't memorizing the entities it was tuned on.

### 5.2 Other benchmarks (lm-eval 0.4.13)

| | Dense | Uniform | OWL | kpa2r10 |
|---|---|---|---|---|
| Average of 7 zero-shot tasks | 70.5 | 64.1 | 64.7 | **65.5** |
| MMLU (0-shot) | 68.4 | 55.6 | 57.8 | **59.7** |
| TriviaQA (1-shot, first 5,000, exact match) | 64.7 | 40.8 | 41.2 | **43.4** |
| NQ-open (1-shot, exact match) | 26.2 | 13.6 | 13.2 | 13.4 |

- **Zero-shot tasks:** BoolQ, RTE, HellaSwag, WinoGrande, ARC-Easy, ARC-Challenge, OpenBookQA. kpa2r10 scores at least as well as OWL on all seven.
- **TriviaQA:**
  - Head to head, kpa2r10 answered 321 questions right that OWL missed, and OWL answered 210 that kpa2r10 missed.
  - Of the TriviaQA questions the dense model answers correctly, kpa2r10 recovers 10.3% of what pruning lost, against 2.1% for OWL.
- **NQ-open:** no method recovers anything.

### 5.3 How well it transfers

| Recovery of forgotten facts | CounterFact | TriviaQA |
|---|---|---|
| OWL | 23.6% | 2.1% |
| kpa2r10 | 49.6% | 10.3% |
| Ratio kpa2r10 / OWL | 2.1× | 4.9× |

- **Both methods drop on TriviaQA,** OWL by about 11× and kpa2r10 by about 5×. OWL was never fitted to CounterFact, so the drop looks like a property of the benchmark rather than overfitting.
- **A likely reason** is that TriviaQA needs a whole multi-token answer, not just the first token.
- **The relative lead over OWL grows** on TriviaQA.

## 6. Cost
- **One round:** the curve sweep (192 configurations at about 2 seconds each, plus model loading) takes minutes of H100 time. The LP solves in under a second.
- **The rest:** one Wanda prune per schedule, plus evaluation.

## 7. Related work and where this differs
- **Pruning loses facts:** known from Jin et al. (ICLR 2024), LLM-KICK and Hoang et al. (2023). New here: localizing it to early MLPs through compounding subject-token error, and showing per-layer objective fixes fail.
- **Layer-wise allocation:** OWL, AlphaPruning, DSA, BESA, LayerIF, Lua-LLM, PALS and LADDER allocate by outliers, spectra, reconstruction error, LM loss or zero-shot accuracy. None of them optimizes a knowledge objective.
- **Sensitivity databases plus budget solvers:** SPDY, OBC, HAWQ-style integer programs and EvoPress. The solver isn't new. EvoPress also shows that adding up per-layer errors fails, which the trust-region iteration here addresses.
- **Knowledge-motivated pruning (2026):**
  - *Dart* is dynamic structured FFN pruning with a fixed depth prior, and uses no fact metric.
  - *Agent-guided pruning* uses an LLM agent with LM-loss signals and a perplexity rollback, compared against N:M baselines only.
- **TPLO** (EMNLP Findings 2025) adjusts OWL's allocation toward layers with truth-discriminative probe features. It's a heuristic, and targets lie-detection probes rather than fact recall.
- **Apparent novelty:** allocation driven by measured fact damage under explicit perplexity constraints, compared at matched perplexity; the exchange-rate diagnosis; and the negative results on per-layer objective fixes.
- **To reconcile:** UniComp (2026) claims factual recall is robust to compression, probably because it measures knowledge with multiple-choice tasks.

## 8. Limitations and open questions
- **Scope:** one model, one sparsity level, one seed, Wanda only. SparseGPT updates the remaining weights, so the nested-mask trick doesn't apply directly.
- **Format overlap:** curves and the main evaluation both use CounterFact-format prompts. Subjects are held out, but templates aren't. TriviaQA and MMLU gains are real but smaller.
- **Dependence on OWL:** round 2 starts from OWL. It's untested whether two rounds from uniform also reach about 50% recovery.
- **Missing baselines:** EvoPress with fact loss as its fitness; LayerIF with a knowledge validation set.
- **Possible improvement:** measure damage curves on a mix of question formats, not CounterFact alone.
