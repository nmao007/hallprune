# Knowledge-priced sparsity allocation for LLM pruning

Nov 29, 2026 · nathan

## Summary

**Main claim (Dec 28, 2026):** at matched perplexity, knowledge-priced allocation recovers more than half of the facts uniform pruning forgets, while MMLU and the zero-shot average stay within about one point of uniform pruning or improve. It recovers 60.2% on Llama-3.1-8B-Instruct and 56.9% on Qwen3-8B, against 23.6% and 7.3% for OWL (Wanda, 50%, kpaU4m12). The evidence and limits are in "Fact recovery against general benchmarks".

- **Problem:** one-shot pruning (Wanda, SparseGPT) to 50% barely moves perplexity, but the model forgets about 38% of the facts it used to recall.
- **Diagnosis:** the loss comes from early-layer MLPs. Error at subject tokens starts modest in each layer and compounds downstream, so fixes to the per-layer pruning objective don't help.
- **Method:** measure how much fact damage and how much perplexity damage each attention and MLP block causes as its sparsity changes. Then solve a linear program that minimizes fact loss at fixed model size and perplexity.
- **Result:** kpa2r10 also beats OWL on MMLU (+1.9 points), TriviaQA (+2.2 points) and the average of seven zero-shot tasks (+0.8), and ties on NQ-open.
- **Mixed formats:** fitting the curves on CounterFact plus TriviaQA and NQ train questions (kpa3mix10) lifts held-out TriviaQA by 3.1 points and NQ-open by 1.1 points over OWL, both significant. It keeps 43% CounterFact recovery, and its perplexity is lower than OWL's.
- **Mixed formats from uniform:** kpaM4m12 has the best QA scores (TriviaQA 47.2, NQ-open 14.7, against 41.2 and 13.2 for OWL) at perplexity 10.51, but it only ties OWL on MMLU and is 0.6 points lower on the zero-shot average. kpa3mix10 also only ties OWL on MMLU (57.5) and the zero-shot average (64.8). No schedule wins everywhere yet: fitting on QA data costs the MMLU gain.
- **OWL's tuning:** no OWL strength from λ = 0.04 to 0.16 recovers more than 38.7% of forgotten facts, and that one costs perplexity 11.13.
- **From uniform:** iterating from uniform instead of OWL recovers 60.2% of forgotten facts at perplexity 10.50 (kpaU4m12), against 49.6% for kpa2r10 at 10.51 and 23.6% for OWL at 10.52. It also has the best MMLU (60.7) and zero-shot average (65.9) of the pruned models measured, but it trails kpa2r10 on TriviaQA (42.4 vs 43.4) and only ties OWL on NQ-open.
- **SparseGPT:** the Wanda-fitted kpaU4m12 schedule transfers. With SparseGPT it recovers 53.2% of forgotten facts against 25.8% for OWL, at equal C4 loss and slightly lower perplexity (10.41 vs 10.45). MMLU is 1.4 points higher (z 4.4), TriviaQA 1.7 higher (z 3.1), and the zero-shot average and NQ-open tie.
- **Second model:** the same recipe, unchanged, works on Qwen3-8B. It recovers 56.9% of the facts uniform forgets, against 7.3% for OWL, at slightly lower perplexity than both (11.34, 11.35 and 11.40). The benchmark gains do not carry over: kpaU4m12 is 1.0 point below uniform on MMLU (z −3.5) and 0.9 below on the zero-shot average, and roughly level with OWL (+0.5 and −0.3).

## Setup

All experiments prune Llama-3.1-8B-Instruct (fp16) to 50% unstructured sparsity, allocated across 64 groups.

- **Pruning methods:** Wanda for the method; SparseGPT too for parts of the diagnosis. Both use 128 C4 training sequences of 2,048 tokens for calibration, seed 0. SparseGPT uses damping 0.01.
- **What is pruned:** only the decoder's linear layers. Embeddings, norms and the output head stay dense.
- **Groups:** the attention block (q, k, v, o) and the MLP block (gate, up, down) of each of the 32 layers. Attention is 41.9M weights per layer, the MLP 176.2M.

Background on the methods:

- **Wanda** scores each weight by |W| times its input feature's norm and removes the lowest-scoring weights in each output row. It never updates the remaining weights.
- **SparseGPT** prunes using second-order information and updates the remaining weights to compensate.
- **OWL** gives lower sparsity to layers with more activation outliers.
- **AlphaPruning** sets each layer's sparsity from the heavy-tailed shape of its weight spectrum.

## Measuring fact loss

The recall benchmark tracks 987 CounterFact facts the unpruned model knows. Wanda forgets 377 of them at 50% sparsity, and SparseGPT forgets 361.

- **Facts:** 4,000 CounterFact prompts such as "Mount Wade is located in" → "Antarctica", kept only where the true and false objects start with different tokens. The target is the first token of the true object; nearly all objects are a single token.
- **Recall:** a model recalls a fact when the target is its top-1 next-token prediction at the prompt's last token. The dense model recalls 987 of the 4,000.
- **Groups per pruned model:** *forgotten* means dense recalls it and pruned doesn't. *Kept* means both recall it (Wanda 610, SparseGPT 626).
- **Split:** fit and test halves by subject, so anything fitted on fit facts is tested on entities it never saw.
- **Metrics:** *recovery* (the headline) is the share of forgotten facts recalled again. *Collateral damage* is the share of kept facts lost. Median target rank, mean target probability and per-fact negative log-likelihood (NLL) serve as continuous measures.

## Diagnosis: where pruning loses facts

Fact loss comes from early-layer MLPs through compounding subject-token error, and changing the per-layer objective doesn't fix it.

### Logit lens

The hidden state at the prompt's last token after each layer is projected through the final norm and output head, giving the target's rank at each depth. It asks whether a forgotten answer surfaces mid-network and is then lost, or never surfaces. The lens is only reliable in the second half of the network.

### Weight mixing

- **Restore:** put dense weights back into some blocks of the pruned model. This shows which blocks are *necessary* to fix the loss.
- **Reverse:** prune only some blocks of the dense model. This shows which blocks are *sufficient* to cause it.
- **Granularities:** blocks of consecutive layers × {attention, MLP, both}; single layers; and a cumulative restore of layers 0..k.
- **Control:** each configuration also records held-out C4 loss (64 validation documents of 256 tokens). Both measures are normalized to "share of the dense-to-pruned gap closed (or reproduced)".

**Finding:** early layers cause fact loss out of proportion to their perplexity cost, so fact loss is not just general degradation.

### Local vs end-to-end damage

At every layer, attention and MLP outputs are compared between dense and pruned models (norm ratio, cosine, relative error), split by token role: subject tokens, last subject token, other tokens, last prompt token, and C4 tokens as a control.

- **Local:** the pruned block gets the dense model's input. Layers 0–3 reconstruct subject tokens only 15–20% worse than other tokens.
- **End to end:** each model runs on its own residual stream. By layer 4, subject-token residual error is 0.645 against about 0.39 for other tokens.
- **Forgotten vs kept facts:** they have the same local error, so per-layer error can't predict which facts are lost.

This fits mechanistic work showing early MLPs build the subject representation (Geva et al. 2023; Meng et al., ROME).

### Fixes to the per-layer objective (negative results)

- **Truth-direction penalties** in SparseGPT's Hessian, using a rank-1 truthfulness probe, contrastive truth subspaces, or an oracle subspace from the evaluation statements themselves. None beat plain SparseGPT.
- **Subject-token Hessian:** H = H\_C4 + c·H\_subject on layers 0–7, with subject tokens a share ρ of the trace and calibration subjects disjoint from the recall facts. Recall moved from 65.3% to 67.3%, not significant, with about 130 facts flipping each way.

**Conclusion:** the lever is how much each group is pruned, which is sparsity allocation.

## Method: knowledge-priced allocation

Each group's sparsity is priced in fact damage and in perplexity damage. Sparsity then moves from groups where it is expensive for facts to groups where it is cheap, at fixed size and perplexity.

```mermaid
flowchart LR
  A["<b>Base model</b><br/>round 1: uniform<br/>round 2: OWL"] --> B["<b>Damage curves</b><br/>64 groups, 3 levels<br/>facts, C4, WikiText"]
  B --> C["<b>Convexify</b><br/>piecewise linear,<br/>rising slopes"]
  C --> D["<b>Solve the LP</b><br/>min fact loss,<br/>size and ppl fixed"]
  D --> E["<b>Re-prune</b><br/>Wanda at the<br/>new sparsities"]
  E -- "next round: re-measure the curves around the new model" --> A
```

*Each round measures 64 damage curves, then one LP sets every group's sparsity.*

The main result took two rounds: curves around uniform, then curves re-measured around OWL's pruned model.

### Damage curves

For each of the 64 groups, that group alone is set to sparsity s while the other 63 stay at the base model. Three things are measured:

- **Fact NLL:** per-fact NLL of the target on the 987 dense-known facts.
- **C4 loss:** the same 64 held-out validation documents of 256 tokens.
- **WikiText loss:** 32 WikiText-2 *training* windows of 1,024 tokens. Reported perplexity uses the *test* split, which the constraint never sees.

The curves use nested masks, with no re-pruning:

- **Why it works:** Wanda never updates weights, so a group at any sparsity is the dense weights masked by Wanda's per-row ranking, score = |W\_dense| · √(mean squared input). The input statistics come from the base pruned model.
- **Above the base:** drop the lowest-scoring kept weights in each row.
- **Below the base:** restore the highest-scoring pruned weights.
- **Result:** the base is reproduced exactly and curves are nested. Each point is a mask swap plus a forward pass, about 2 seconds on an H100.

Levels, 192 configurations per round:

- **Round 1 (base = uniform 50%):** s ∈ {0.3, 0.6, 0.7}.
- **Round 2 (base = OWL):** each group's OWL sparsity −0.2, +0.1 and +0.2.

### From measurements to curves

- **Relative to base:** each curve is the change from the base model, so it is 0 at the base sparsity.
- **Fit facts only:** fact damage averages the fit-subject facts; test-subject facts stay held out.
- **Piecewise linear** between the measured points.
- **Convexified:** slopes are made non-decreasing by pool-adjacent-violators. The data support it: the median ratio of damage at 70% to damage at 60% is 2.5–2.9, against 2.0 for a straight line. This also smooths noise in late layers' tiny fact effects.

### The optimization

Minimize total fact damage subject to perplexity, size and bound constraints:

```math
\begin{aligned}
\min_{s}\ & \textstyle\sum_g F_g(s_g) \\
\text{s.t. } & \textstyle\sum_g C_g(s_g) \le \Delta C, \quad \sum_g W_g(s_g) \le \Delta W \\
& \textstyle\sum_g w_g\, s_g = \sum_g w_g\, b_g \\
& \max(\ell,\ b_g - r) \le s_g \le \min(h,\ b_g + r)
\end{aligned}
```

Here F, C and W are each group's fact, C4 and WikiText-train curves. w is group size, b is the base sparsity, and r is a trust radius. The last layer's MLP is pinned at its base sparsity, because its C4 cost is extreme (+0.127 nats at 70%).

- **Why it's an LP:** with convex piecewise-linear curves, each group's sparsity splits into segment variables, each between 0 and its segment length. Every term is then linear, and convexity makes segments fill in order. HiGHS solves it exactly in under a second.
- **Lagrangian reading:** at the optimum, every group not at a bound trades at the same marginal rate.

```math
\frac{\partial F_g}{\partial s} + \lambda_C \frac{\partial C_g}{\partial s} + \lambda_W \frac{\partial W_g}{\partial s} = \mu\, w_g
```

- **What the prices mean:** λ is the price of perplexity and μ the price of size. Groups with high fact damage per unit of perplexity damage get less sparsity.
- **Example:** from 50% to 60%, layer 1's MLP costs about 25× more fact NLL than layer 25's MLP, but only about 3× more C4 loss.

### Iteration around a better base

Curves move one group at a time, but the solution moves all 64 at once, and interactions break the additive model for large moves. For example, protecting early layers cleans the inputs to every later layer.

- **Round 1, around uniform:** the curves got OWL's effect backwards. They predicted OWL would raise C4 loss by 0.016, but it lowered it by 0.015, so the target "no worse than OWL's predicted change" was too loose. With bounds \[0.4, 0.6\] the result was 45.6% recovery at perplexity 10.86, against OWL's 10.52.
- **Round 2, around OWL's model:** curves were re-measured with OWL as the base. The constraint becomes ΔC ≤ 0 and ΔW ≤ 0, which needs no prediction. A trust radius of r = 0.10 (kpa2r10, the main result) or 0.15 (kpa2r15) keeps moves where the curves hold. The predicted change in C4 and WikiText loss was about zero, and that's what happened.

### Final model

The solved per-matrix sparsities go to standard sequential Wanda. It re-prunes from dense with the same calibration data, each matrix at its assigned sparsity.

## Baselines and evaluation

Every schedule is compared at matched perplexity, with OWL as the main baseline.

| Schedule | How sparsity is set |
| --- | --- |
| Uniform | 50% everywhere |
| OWL | Outlier ratio per layer (threshold 5× the layer's mean Wanda score), max deviation λ = 0.08, so 42–58% per layer |
| AlphaPruning | Heavy-tail exponent of each weight spectrum, ε = 0.3, averaged per layer |
| early\_step | Layers 0–7 at 35%, the rest at 55% (a hand-made prior) |

The evaluations:

1. **Recall:** recovery on all 987 known facts and on held-out test subjects, plus paired counts of facts fixed and broken against OWL.
2. **Perplexity:** WikiText-2 test perplexity and held-out C4 loss.
3. **General ability:** lm-eval 0.4.13, zero-shot BoolQ, RTE, HellaSwag, WinoGrande, ARC-Easy, ARC-Challenge and OpenBookQA. Normalized accuracy for HellaSwag, ARC and OpenBookQA.
4. **Knowledge in other formats:** MMLU (0-shot), plus NQ-open and the first 5,000 TriviaQA questions (1-shot, exact match). QA recovery counts only questions the dense model answers correctly, with paired tests against OWL.

## Results

kpa2r10 matches OWL's perplexity (10.51 vs 10.52) and brings back 49.6% of forgotten facts against OWL's 23.6%. All results are Wanda at 50% on Llama-3.1-8B-Instruct.

### Recall benchmark (987 dense-known CounterFact facts)

| Schedule | Recall | Recovery | Recovery, test subjects | WikiText-2 ppl | C4 loss |
| --- | --- | --- | --- | --- | --- |
| Uniform | 61.8% | 0 | — | 10.72 | 2.786 |
| OWL | 69.0% | 23.6% | — | 10.52 | 2.771 |
| AlphaPruning | 63.8% | 13.5% | — | 11.01 | 2.813 |
| early\_step | 77.0% | 45.4% | — | 11.09 | 2.791 |
| Round 1, bounds \[0.4, 0.6\] | — | 45.6% | 47.2% | 10.86 | 2.792 |
| **kpa2r10** | **78.5%** | **49.6%** | **51.1%** | **10.51** | **2.769** |
| kpa2r15 | 80.5% | 54.1% | 58.3% | 10.62 | 2.777 |

- **Against OWL, fact by fact:** kpa2r10 brings back 108 facts and loses 14.
- **Held-out subjects** do as well as fit subjects, so the method isn't memorizing the entities it was tuned on.

### Other benchmarks (lm-eval 0.4.13)

|  | Dense | Uniform | OWL | kpa2r10 |
| --- | --- | --- | --- | --- |
| Average of 7 zero-shot tasks | 70.5 | 64.1 | 64.7 | **65.5** |
| MMLU (0-shot) | 68.4 | 55.6 | 57.8 | **59.7** |
| TriviaQA (1-shot, first 5,000) | 64.7 | 40.8 | 41.2 | **43.4** |
| NQ-open (1-shot) | 26.2 | 13.6 | 13.2 | 13.4 |

- **Zero-shot:** kpa2r10 is at least as good as OWL on all seven tasks.
- **TriviaQA:** kpa2r10 answered 321 questions right that OWL missed, and OWL answered 210 that kpa2r10 missed.
- **NQ-open:** none of these schedules recovers anything. Fitting on mixed formats does (kpa3mix10, below).

### How well it transfers

On TriviaQA questions the dense model answers correctly, kpa2r10 recovers 10.3% of what pruning lost, against 2.1% for OWL.

- **Both methods drop on TriviaQA:** OWL's recovery falls from 23.6% to 2.1% and kpa2r10's from 49.6% to 10.3%.
- **OWL was never fitted to CounterFact,** so the drop looks like a property of the benchmark, likely because TriviaQA needs a whole multi-token answer.
- **kpa2r10's lead over OWL grows** from 2.1× on CounterFact to 4.9× on TriviaQA.

### Mixed-format curves: is the drop format overfitting?

Partly. Fitting the curves on all three formats raises QA recovery but gives up some CounterFact recovery. QA recovery still stays far below CounterFact's.

The schedule, kpa3mix10, uses kpa2r10's LP and constraints: C4 and WikiText loss no worse than OWL, each group within OWL ± 0.1, and the last MLP pinned. Only the fact objective changes. It averages three sources, each scored by answer NLL and divided by that source's own OWL-to-dense gap, so no source dominates by scale:

- **CounterFact:** the 509 fit-subject facts among the 987 dense-known ones, as before. The other 478 are test-subject facts and stay held out.
- **TriviaQA train:** 1,294 questions the dense model answers correctly, scored by the NLL of its full multi-token answer.
- **NQ-open train:** 884 such questions.

The benchmarks use the validation splits, so every QA score below is held out from fitting. 17 of the 64 groups moved relative to kpa2r10, none by more than 0.1.

|  | OWL | kpa2r10 | kpa3mix10 |
| --- | --- | --- | --- |
| TriviaQA exact match (first 5,000) | 41.22 | 43.44 | **44.36** |
| Share of OWL-to-dense TriviaQA gap recovered | — | 9.4% | **13.4%** |
| TriviaQA wins / losses vs OWL (z) | — | 321 / 210 (4.8) | 379 / 222 (6.4) |
| NQ-open exact match (3,610) | 13.16 | 13.38 | **14.27** |
| Share of OWL-to-dense NQ gap recovered | — | 1.7% | **8.5%** |
| NQ-open wins / losses vs OWL (z) | — | 96 / 88 (0.6) | 127 / 87 (2.7) |
| CounterFact recall of dense-known facts | 0.690 | **0.785** | 0.759 |
| Uniform-forgotten facts recovered | 23.6% | **49.6%** | 42.7% |
| CounterFact recall, held-out subjects | 0.692 | **0.795** | 0.768 |
| C4 loss | 2.7706 | 2.7692 | **2.7596** |
| WikiText-2 perplexity | 10.521 | 10.509 | **10.461** |

- **Against kpa2r10 directly:** kpa3mix10 wins 275 and loses 229 TriviaQA questions (z 2.0), and wins 102 and loses 70 on NQ-open (z 2.4). NQ-open goes from a tie with OWL to a significant gain.
- **The trade-off matched the LP's prediction:** in share of each source's gap, CounterFact went from −0.44 to −0.33 predicted, while TriviaQA went from −0.03 to −0.14 and NQ from −0.05 to −0.16.
- **kpa3mix10 beats OWL on every measure here,** with lower C4 loss and perplexity too. The LP met the perplexity constraints with room to spare, so the comparison with OWL is no longer at exactly matched perplexity, but it favors kpa3mix10 on both axes.
- **What remains:** even trained on QA, allocation recovers only about 13% of TriviaQA's OWL-to-dense gap. The same net measure on CounterFact is 22% for kpa3mix10 and 31% for kpa2r10. Most of the multi-token answer loss looks out of reach for reallocation within ± 0.1 of OWL. A wider radius, or a method that changes which weights are kept within a layer, would be needed to go further.

### Iterating from uniform, without OWL’s schedule

Starting from uniform works better than starting from OWL. At perplexity 10.50 it recovers 60.2% of forgotten facts (kpaU4m12), against 49.6% for kpa2r10 at 10.51 and 23.6% for OWL at 10.52.

Each round re-measures the curves around the previous round’s own model, solves the LP, and re-prunes from dense. OWL’s schedule is never used. Its measured C4 and WikiText-train losses only set the loss budget.

| Schedule | Max move per group | Recall | Recovery | Recovery, test subjects | WikiText-2 ppl | C4 loss |
| --- | --- | --- | --- | --- | --- | --- |
| OWL | — | 69.0% | 23.6% | 23.3% | 10.52 | 2.771 |
| kpa2r10 (from OWL) | ± 0.10 | 78.5% | 49.6% | 51.1% | 10.51 | 2.769 |
| kpa2r15 (from OWL) | ± 0.15 | 80.5% | 54.1% | 58.3% | 10.62 | 2.777 |
| kpaU1 (round 1) | ± 0.10 | 66.2% | 15.9% | 18.9% | 10.30 | 2.747 |
| kpaU2 (round 2) | ± 0.10 | 81.0% | 55.2% | 56.7% | 10.72 | 2.789 |
| kpaU3 (round 3) | ± 0.05 | 84.1% | 62.6% | 63.9% | 10.61 | 2.776 |
| kpaU4 (round 4) | ± 0.05 | 84.2% | 61.8% | 60.6% | 10.61 | 2.773 |
| kpaU5 (round 5) | ± 0.05 | 84.6% | 62.6% | 63.3% | 10.63 | 2.777 |
| kpaU4m4 (round 4 + tighter budget) | ± 0.05 | 83.8% | 61.5% | 62.2% | 10.57 | 2.772 |
| kpaU4m8 (round 4 + tighter budget) | ± 0.05 | 84.3% | 62.9% | 64.4% | 10.53 | 2.765 |
| kpaU4m12 (round 4 + tighter budget) | ± 0.05 | 83.4% | 60.2% | 61.1% | 10.50 | 2.762 |

- **Gains level off at round 3.** Rounds 4 and 5 change recall by less than half a point each.
- **Round 1 was too cautious.** It landed at perplexity 10.30, well under the budget, with little recovery. Round 2 spent that slack on facts.
- **Against OWL, fact by fact:** kpaU4m12 brings back 150 facts and loses 8. Against kpa2r10 it brings back 70 and loses 22 (z 5.0; on test subjects 32 and 12, z 3.0).
- **Matching OWL’s perplexity costs little.** Rounds 3–5 overshot to about 10.6. One more LP step from round 4, with both loss limits lowered by 0.004, 0.008 or 0.012 nats (m4, m8, m12), brings perplexity down to 10.50 and keeps recovery above 60%. kpaU4m12 is the only one of the three below OWL’s perplexity.
- **Library versions don’t affect the comparison.** The GPU image doesn’t pin torch or transformers, so the earlier models were measured again. Perplexity for uniform, OWL and kpa2r10 matched the original values, and no known fact changed for OWL or kpa2r10.
- **Other benchmarks are mixed.** kpaU4m12 is the best pruned model measured on MMLU and the zero-shot average, but its extra CounterFact recovery doesn't carry over to closed-book QA:

|  | Dense | OWL | kpa2r10 | kpa3mix10 | kpaU4m12 |
| --- | --- | --- | --- | --- | --- |
| Average of 7 zero-shot tasks | 70.5 | 64.7 | 65.5 | 64.8 | **65.9** |
| MMLU (0-shot) | 68.4 | 57.8 | 59.7 | 57.5 | **60.7** |
| TriviaQA (1-shot, first 5,000) | 64.7 | 41.2 | 43.4 | **44.4** | 42.4 |
| NQ-open (1-shot) | 26.2 | 13.2 | 13.4 | **14.3** | 13.0 |

- **TriviaQA:** kpaU4m12 beats OWL (362 wins, 305 losses, z 2.2) but loses to kpa2r10 (253 / 307, z −2.3) and kpa3mix10 (266 / 366, z −4.0). It recovers 4.8% of the OWL-to-dense gap, against 9.4% and 13.4%.
- **NQ-open:** a tie with OWL (113 / 120, z −0.5) and kpa2r10 (95 / 110, z −1.0), and worse than kpa3mix10 (91 / 138, z −3.1).
- **Zero-shot tasks:** it beats OWL on five of seven, ties on ARC-Challenge and is 0.6 points lower on OpenBookQA. RTE (+6.1) accounts for most of the gain in the average.
- **Reading:** more recovery on the CounterFact format came with less on TriviaQA, which is consistent with overfitting to that format. Iterating from uniform with the mixed-format curves (next section) tests this.

### Iterating from uniform with mixed-format curves

This gives the best closed-book QA so far but loses the MMLU and zero-shot gains. No single schedule wins everything yet.

The rounds work as in kpaU, but the fact objective is the one from kpa3mix10: CounterFact, TriviaQA train and NQ train, equally weighted. Each source's answer NLL is divided by its own uniform-to-dense gap, fixed over rounds. The final schedule is the first budget margin with perplexity at or below OWL's, a rule set before any benchmark was run.

| Schedule | Recall | Recovery | Recovery, test subjects | WikiText-2 ppl | C4 loss |
| --- | --- | --- | --- | --- | --- |
| kpaM1 (round 1) | 63.4% | 9.8% | 8.9% | 10.39 | 2.753 |
| kpaM2 (round 2) | 73.7% | 39.5% | 42.8% | 10.67 | 2.768 |
| kpaM3 (round 3) | 78.2% | 49.6% | 53.9% | 10.62 | 2.766 |
| kpaM4 (round 4) | 75.6% | 44.6% | 46.1% | 10.67 | 2.772 |
| kpaM4m0 | 76.8% | 47.2% | 51.1% | 10.62 | 2.771 |
| kpaM4m4 | 77.1% | 48.8% | 51.1% | 10.58 | 2.771 |
| kpaM4m8 | 78.6% | 50.1% | 52.8% | 10.55 | 2.767 |
| **kpaM4m12 (final)** | 76.7% | 46.2% | 48.3% | 10.51 | 2.764 |

All pruned schedules below are at perplexity 10.46–10.52:

|  | Dense | OWL | kpa2r10 | kpa3mix10 | kpaU4m12 | kpaM4m12 |
| --- | --- | --- | --- | --- | --- | --- |
| CounterFact recovery | — | 23.6% | 49.6% | 42.7% | **60.2%** | 46.2% |
| TriviaQA (first 5,000) | 64.7 | 41.2 | 43.4 | 44.4 | 42.4 | **47.2** |
| NQ-open | 26.2 | 13.2 | 13.4 | 14.3 | 13.0 | **14.7** |
| MMLU | 68.4 | 57.8 | 59.7 | 57.5 | **60.7** | 57.7 |
| Average of 7 zero-shot tasks | 70.5 | 64.7 | 65.5 | 64.8 | **65.9** | 64.1 |

- **TriviaQA:** kpaM4m12 recovers 25.3% of the OWL-to-dense gap, against 13.4% for kpa3mix10. Wins and losses: 519 / 222 against OWL (z 10.9) and 378 / 238 against kpa3mix10 (z 5.6).
- **NQ-open:** 11.7% of the gap. It beats OWL (160 / 105, z 3.4) and is level with kpa3mix10 (118 / 103, z 1.0).
- **MMLU and zero-shot:** MMLU only ties OWL. The zero-shot average is 0.6 below OWL and level with uniform (64.1). RTE (62.8 vs 65.3) is the largest drop, but four other tasks are also slightly lower.
- **The fact objective decides what is kept.** CounterFact-only rounds help CounterFact, MMLU and zero-shot; mixed rounds help QA. More rounds push each schedule further towards its own objective.
- **Rounds are not monotonic.** Round 4 was worse than round 3 on CounterFact recall and perplexity.
- **kpa3mix10 shows the same trade-off (measured Dec 20, 2026).** MMLU 57.5 against OWL's 57.8 (standard error 0.4) and a zero-shot average of 64.8 against 64.7: both ties. Both schedules fitted on QA data lose the MMLU gain, whether they start from OWL or from uniform.
- **kpa2r10 is the most balanced schedule:** it beats OWL on everything except NQ-open, where it ties. Every schedule now has every benchmark run.

### Transfer to SparseGPT

The schedule fitted with Wanda also works for SparseGPT, without new curves. SparseGPT was run with OWL's and kpaU4m12's sparsities (128 C4 sequences, damping 0.01, seed 0). Recovery is over the 361 facts that uniform SparseGPT forgets.

| Schedule | Recall | Recovery | Recovery, test subjects | WikiText-2 ppl | C4 loss |
| --- | --- | --- | --- | --- | --- |
| Uniform | 63.4% | 0 | 0 | 10.45 | 2.732 |
| OWL | 69.5% | 25.8% | 27.2% | 10.45 | 2.732 |
| **kpaU4m12** | **80.2%** | **53.2%** | **55.6%** | **10.41** | **2.732** |

- **Fact by fact against OWL:** kpaU4m12 gains 132 facts and loses 26 (z 8.4). On test subjects it gains 66 and loses 16 (z 5.5).
- **Matched quality without tuning:** C4 loss is equal to four decimals and perplexity is slightly lower, so no re-solve was needed.
- **Slightly smaller than with Wanda:** recovery is 53.2% against 60.2% there.
- **Limits:** one seed and one model. Uniform was pruned earlier on an H100; OWL and kpaU4m12 ran together on an RTX Pro 6000.

Benchmarks on the same two SparseGPT models (Dec 27, 2026):

|  | OWL | kpaU4m12 | Question by question |
| --- | --- | --- | --- |
| MMLU | 59.9 | **61.3** | 1,117 wins, 920 losses (z 4.4) |
| Average of 7 zero-shot tasks | 65.7 | 65.8 | tie |
| TriviaQA (first 5,000) | 42.4 | **44.1** | 393 wins, 310 losses (z 3.1) |
| NQ-open | 12.2 | 12.1 | 125 wins, 126 losses (z −0.1) |

- **MMLU transfers, with a smaller gain:** +1.4 points, against +3.0 with Wanda.
- **The zero-shot gain doesn't transfer:** +0.1, against +1.2 with Wanda. BoolQ is better (z 3.4) and ARC-Easy worse (z −2.6); the other five show no significant difference.
- **QA behaves as with Wanda:** TriviaQA is 1.7 points higher (+1.1 with Wanda), 7% of the OWL-to-dense gap, and NQ-open ties.

### Second model: Qwen3-8B

`scripts/kpa_local.py` ran the from-uniform, CounterFact-only recipe with the Llama settings unchanged (Wanda, 50%, seed 0; Dec 28, 2026). Qwen3-8B knows 516 of the 4,000 facts (Llama knows 987), and uniform pruning forgets 123 of them. Uniform is the reference here because its perplexity is lower than OWL's, so its measured losses are the budget.

| Schedule | Recall | Recovery | Recovery, test subjects | C4 loss | Perplexity | Gained / lost vs uniform |
|---|---|---|---|---|---|---|
| Dense | 100% | – | – | 2.7020 | 9.724 | – |
| Uniform (reference) | 76.2% | 0% | 0% | 2.8993 | 11.354 | – |
| OWL | 72.5% | 7.3% | 10.0% | 2.8938 | 11.401 | 9 / 28 (z −3.1) |
| kpaU1 | 80.4% | 30.9% | 28.3% | 2.8956 | 11.293 | 38 / 16 (z 3.0) |
| kpaU2 | 87.8% | 54.5% | 51.7% | 2.9105 | 11.645 | 67 / 7 (z 7.0) |
| kpaU3 | 88.8% | 58.5% | 48.3% | 2.8953 | 11.433 | 72 / 7 (z 7.3) |
| kpaU4 | 88.4% | 57.7% | 51.7% | 2.9044 | 11.485 | 71 / 8 (z 7.1) |
| kpaU4m0 | 88.2% | 58.5% | 53.3% | 2.9079 | 11.473 | 72 / 10 (z 6.8) |
| kpaU4m4 | 88.8% | 59.3% | 53.3% | 2.9052 | 11.444 | 73 / 8 (z 7.2) |
| kpaU4m8 | 88.2% | 57.7% | 51.7% | 2.9003 | 11.375 | 71 / 9 (z 6.9) |
| **kpaU4m12 (final)** | **88.4%** | **56.9%** | **51.7%** | 2.8996 | **11.338** | **70 / 7 (z 7.2)** |

- **Held-out subjects:** kpaU4m12 recalls 86.4% against 75.2% for uniform (31 gained, 4 lost, z 4.6) and 71.5% for OWL (42 gained, 6 lost, z 5.2).
- **OWL does not carry over:** on Qwen3-8B it recalls fewer facts than uniform.
- **The schedule is model-specific:** by relative depth, the Qwen and Llama kpaU4m12 schedules are essentially uncorrelated (−0.06 for attention, 0.08 for MLPs). Both prune the first third of the MLPs least (average 0.43 and 0.42). What transfers is the recipe, not the numbers.
- **Caveats:** the margin is chosen by WikiText-2 test perplexity, as on Llama. C4 loss equals uniform's and is slightly above OWL's (2.8996 vs 2.8938). One seed. TriviaQA and NQ-open have not been run.
- **Cost:** 70 minutes on one RTX Pro 6000, about $5.40.

**MMLU and zero-shot (all questions, 0-shot, same setup as Llama):**

| Task | Dense | Uniform | OWL | kpaU4m12 | vs uniform (z) | vs OWL (z) |
|---|---|---|---|---|---|---|
| MMLU | 72.90 | **65.62** | 64.07 | 64.60 | −3.5 | 1.8 |
| Zero-shot average | 69.47 | **65.52** | 64.92 | 64.64 | – | – |
| BoolQ | 86.61 | 85.05 | 84.68 | 84.40 | −1.4 | −0.6 |
| RTE | 77.62 | 70.04 | 68.59 | 72.56 | 1.6 | 2.2 |
| HellaSwag | 75.00 | 66.91 | 66.20 | 64.91 | −8.2 | −5.4 |
| WinoGrande | 68.19 | 68.75 | 67.40 | 67.88 | −0.7 | 0.4 |
| ARC-Easy | 80.72 | 77.82 | 78.20 | 76.73 | −2.1 | −2.7 |
| ARC-Challenge | 56.57 | 52.30 | 52.39 | 49.40 | −2.9 | −2.8 |
| OpenBookQA | 41.60 | 37.80 | 37.00 | 36.60 | −0.9 | −0.3 |

- **General benchmarks drop slightly here.** kpaU4m12 is significantly below uniform on MMLU, HellaSwag, ARC-Easy and ARC-Challenge, and below OWL on HellaSwag and both ARC sets. No task is significantly better than uniform.
- **Matching perplexity does not rule this out.** kpaU4m12 has slightly lower perplexity than uniform and equal C4 loss, yet scores lower on these tasks.
- **Cause not known.** One hypothesis is that the CounterFact-only objective takes capacity from other skills. Possible fixes: more formats in the objective, or a third loss budget on held-in multiple-choice or commonsense data.

### Fact recovery against general benchmarks

The claim is that kpaU4m12 recovers lost facts without falling far behind on general benchmarks. It is not that it wins on them.

**kpaU4m12 compared with uniform:**

| | Llama-3.1-8B-Instruct | Qwen3-8B |
|---|---|---|
| Uniform-forgotten facts recovered | 60.2% | 56.9% |
| Perplexity, kpaU4m12 / uniform | 10.50 / 10.72 | 11.34 / 11.35 |
| MMLU | +5.2 | −1.0 |
| Zero-shot average | +1.8 | −0.9 |

**Damage relative to the dense model (lower is better):**

| | Uniform | OWL | kpaU4m12 |
|---|---|---|---|
| Llama: known facts forgotten (of 987) | 377 | 306 | **164** |
| Llama: MMLU points lost | 12.9 | 10.7 | **7.7** |
| Llama: zero-shot points lost | 6.4 | 5.8 | **4.6** |
| Qwen: known facts forgotten (of 516) | 123 | 142 | **60** |
| Qwen: MMLU points lost | **7.3** | 8.8 | 8.3 |
| Qwen: zero-shot points lost | **4.0** | 4.6 | 4.8 |
| Qwen: HellaSwag points lost | **8.1** | 8.8 | 10.1 |

- **Size of the Qwen drop:** about 14% more MMLU damage than uniform, for about half the forgotten facts. OWL's MMLU is 1.6 points below uniform's.
- **Significance:** the MMLU drop (z −3.5) and the HellaSwag drop (z −8.2) are unlikely to be question-sampling luck. These z-scores don't cover the choice of calibration sample, since each schedule was pruned once with seed 0.

**How to state it in the paper:**

- Give the numbers. Avoid "no loss" or "comparable", because the Qwen MMLU drop is significant.
- "Within about one point" holds only for MMLU and the zero-shot average. Also report the worst tasks: on Qwen, ARC-Challenge falls 2.9 points and HellaSwag 2.0.
- Use uniform as the common baseline on both models. It is the stronger baseline on Qwen, and OWL is the stronger one on Llama, so report both.
- Don't claim that the method improves general benchmarks. That holds on Llama only.

### Is OWL just under-tuned?

No. OWL was also run at λ = 0.04, 0.12 and 0.16, and no strength comes close to kpa. All four use the same outlier ratios, so only λ changes.

| Schedule | Layer sparsity range | Recall | Recovery | Recovery, test subjects | WikiText-2 ppl | C4 loss |
| --- | --- | --- | --- | --- | --- | --- |
| OWL, λ = 0.04 | 46–54% | 65.6% | 14.1% | 16.7% | 10.51 | 2.768 |
| OWL, λ = 0.08 (the baseline) | 41–57% | 69.0% | 23.6% | 23.3% | 10.52 | 2.771 |
| OWL, λ = 0.12 | 37–61% | 72.3% | 33.2% | 32.8% | 10.69 | 2.791 |
| OWL, λ = 0.16 | 32–64% | 74.2% | 38.7% | 40.0% | 11.13 | 2.834 |
| kpa2r10 | 31–67% | 78.5% | 49.6% | 51.1% | 10.51 | 2.769 |
| kpaU4m12 | 30–70% | 83.4% | 60.2% | 61.1% | 10.50 | 2.762 |

- **A stronger OWL buys recall with perplexity.** Going from λ = 0.08 to 0.16 adds 15 points of recovery but raises perplexity from 10.52 to 11.13.
- **kpa beats every strength on both axes.** kpaU4m12 has more recovery and lower perplexity than all four. Against the strongest OWL, fact by fact, it gains 107 and loses 16 (z 8.2); kpa2r10 gains 65 and loses 22 (z 4.6).
- **Bigger moves alone don't explain kpa's gain.** OWL at λ = 0.16 moves layers over a similar range and still recovers much less.
- **λ = 0.08 was a fair choice.** It has the most recovery of the OWL runs near perplexity 10.5.

## Cost

One round of curves takes minutes of H100 time: 192 configurations at about 2 seconds each, plus model loading. The LP solves in under a second. The rest is one Wanda prune per schedule, plus evaluation.

The five from-uniform rounds took 36 minutes on one H100, including four curve sweeps of 128 configurations each, five prunes and five recall evaluations.

## Related work and differentiation

No prior work found allocates sparsity by measured fact damage under explicit perplexity constraints, or compares to OWL at matched perplexity. The solver itself is not new.

| Area | Prior work | How this differs |
| --- | --- | --- |
| Pruning loses facts | [Jin et al., ICLR 2024](https://arxiv.org/abs/2310.04680); [LLM-KICK](https://arxiv.org/abs/2310.01382); [Hoang et al. 2023](https://arxiv.org/abs/2310.00867) | Localizes the loss to early MLPs and compounding subject-token error; shows per-layer objective fixes fail |
| Layer-wise allocation | [OWL](https://arxiv.org/abs/2310.05175), [AlphaPruning](https://www.stat.berkeley.edu/~mmahoney/pubs/neurips-2024-alphapruning.pdf), DSA, BESA, [LayerIF](https://arxiv.org/abs/2505.23811), [Lua-LLM](https://papers.neurips.cc/paper_files/paper/2025/hash/b2c39fe6ce838440faf03a0f780e7a63-Abstract-Conference.html), [PALS](https://arxiv.org/abs/2607.07557), [LADDER](https://arxiv.org/abs/2610.28773) | They allocate by outliers, spectra, reconstruction error, LM loss or zero-shot accuracy; none uses a knowledge objective |
| Sensitivity solvers | [SPDY](https://arxiv.org/abs/2201.13096), OBC, HAWQ-style integer programs, [EvoPress](https://arxiv.org/abs/2410.14649) | Same lineage of solver. EvoPress shows that per-layer errors don't add up, which the trust-region iteration here addresses |
| Knowledge-motivated pruning, 2026 | [Dart](https://arxiv.org/abs/2601.22632); [agent-guided pruning](https://arxiv.org/abs/2601.09694) | Dart is dynamic FFN pruning with a fixed depth prior and no fact metric. The agent method uses LM-loss signals with a perplexity rollback, against N:M baselines only |
| Allocation for truthfulness | [TPLO](https://arxiv.org/abs/2509.00096), EMNLP Findings 2025 | Heuristic OWL variant that favours truth-probe layers; targets lie detection, not fact recall |

[UniComp](https://arxiv.org/abs/2602.09130) (2026) claims factual recall is robust to compression. Its full text confirms that its knowledge score uses MMLU and ARC, which are multiple choice, while our recall measure needs the model to produce the answer. The paper needs to reconcile with it. Mechanism background: [Geva et al. 2023](https://arxiv.org/abs/2304.14767) on subject enrichment in early MLPs.

## Limitations and open questions

The recall result holds on two models (Llama-3.1-8B-Instruct and Qwen3-8B), at one sparsity level and one seed. The curves are always fitted with Wanda; SparseGPT was tested only by transferring the Llama schedule.

- **SparseGPT:** the Wanda-fitted schedule transfers, except for its zero-shot gain (see Results). Fitting curves on SparseGPT itself is untested, since the nested-mask trick doesn't apply.
- **Format overlap:** curves and the main evaluation both use CounterFact-format prompts. Subjects are held out, but templates aren't. The TriviaQA and MMLU gains are real but smaller, and kpaU4m12 recovers more on CounterFact than kpa2r10 but less on TriviaQA.
- **Dependence on OWL:** the schedule doesn’t need OWL as a starting point, since iterating from uniform reaches 60.2% recovery at slightly lower perplexity than OWL. On Llama the loss budget still comes from OWL’s measured losses. On Qwen3-8B it comes from uniform's, so OWL isn't needed there at all.
- **General benchmarks:** on Qwen3-8B, MMLU and the zero-shot average fall about one point below uniform, and the cause is unknown. With one model gaining and one losing, two models can't show which is typical.
- **Margin selection:** the final margin is chosen by WikiText-2 test perplexity on both models. A held-out split would be cleaner.
- **Not run on Qwen3-8B:** TriviaQA, NQ-open, SparseGPT and a second seed.
- **Missing baselines:** EvoPress with fact loss as its fitness, and LayerIF with a knowledge validation set.
- **Multi-token answers:** fitting the curves on mixed formats (kpa3mix10) helps but doesn’t close the gap. Net of newly lost answers, it regains 13.5% of what uniform pruning lost on TriviaQA, against 37% on CounterFact.

## Next steps

Do the cheap checks that could sink the claim first, then widen the scope, then add the baselines reviewers will ask for. GPU costs are rough H100 estimates at about $4 an hour. Earlier estimates in this project ran low, so treat them as lower bounds.

### 1. Stress-test the claim (do first)

| Step | Why it matters | Rough cost |
| --- | --- | --- |
| Fit curves on mixed formats: CounterFact plus TriviaQA and NQ *train* questions, scored by the gold answer's full multi-token NLL. Evaluate on the held-out TriviaQA and NQ splits. | The biggest risk: recovery falls from 50% on CounterFact to 10% on TriviaQA. This tests whether the gap is format overfitting. | Done (kpa3mix10): partly format overfitting. See Results. |
| Iterate from uniform without OWL: round 2 around the round-1 model, constrained to OWL's *measured* C4 and WikiText loss. | Answers "does it need OWL?". If it reaches about 50% recovery, OWL is just a shortcut. | Done (kpaU1–5, kpaU4m4–m12): OWL isn’t needed as a starting point. 60.2% recovery at perplexity 10.50, but weaker TriviaQA than kpa2r10. See Results. |
| Iterate from uniform with the mixed-format curves (CounterFact, TriviaQA and NQ train). | kpaU4m12 is best on CounterFact and MMLU, kpa3mix10 on QA. This tests whether one schedule can do both. | Done (kpaM1–4, kpaM4m12): no. Best on QA, but the MMLU and zero-shot gains disappear. See Results. |
| MMLU and zero-shot tasks on kpa3mix10. | It may be the balanced recipe: it already beats OWL on CounterFact, TriviaQA, NQ-open and perplexity. | Done (Dec 20, 2026): no. MMLU 57.5 and zero-shot average 64.8 both tie OWL. See Results. |
| Trace a recovery-vs-perplexity frontier: OWL at several λ against kpa at several trust radii and targets. | Replaces a single matched point with a curve, the strongest figure for the paper. | OWL side done (λ = 0.04–0.16): kpa wins at every strength. See Results. The kpa side has points from perplexity 10.30 to 10.72; the figure is not drawn yet. |

### 2. Widen the scope

| Step | Why it matters | Rough cost |
| --- | --- | --- |
| Look for the cause of Qwen3-8B's benchmark drop in the saved data: which blocks each schedule cuts hardest, and which MMLU subjects lose. | Explains the main limitation, and shows which fix is worth testing. | Free, no GPU |
| If the cause is clear, add a limit on general ability to the LP and rerun Qwen3-8B. | Optional under the "stays close" claim, but the strongest answer to "the damage just moved from facts to other skills". Fallback: plot recall against MMLU for several schedules. | The method alone took 70 minutes (about $5.40) on an RTX Pro 6000; MMLU and zero-shot take about 8 minutes per model |
| A second sparsity, 60% | Fact loss and OWL's gains are both larger at higher sparsity. | About 2 GPU-hours per model |
| At least one more model: Qwen3-14B or 1.7B with `scripts/kpa_local.py`, or Mistral-7B | "Stays close" is a claim about consistency, and two models is thin support. With a second sparsity, this is the main gap for a main conference. | Qwen3-8B took about 70 minutes for the method plus about 32 for MMLU and zero-shot on four models |
| SparseGPT: first apply Wanda-fitted schedules to SparseGPT; build SparseGPT-specific curves only if that fails | The nested-mask trick doesn't apply, because SparseGPT updates weights. Transferring the schedule may be enough. | Done (Dec 27, 2026): it transfers. 53.2% recovery vs 25.8% for OWL at matched quality. See Results. MMLU (+1.4) and TriviaQA (+1.7) also beat OWL; the zero-shot average and NQ-open tie. |
| A second seed for calibration data and fact split | Rules out a lucky split. | About 1 GPU-hour |

### 3. Baselines and loose ends

- **EvoPress with fact loss as its fitness:** the baseline a reviewer is most likely to ask for. Run a budget version, or argue cost and interpretability with numbers.
- **Reconcile with UniComp:** show that multiple-choice knowledge tests hide recall loss, using MMLU against recall on the same models (data already exists).
- **Test Hoang et al.'s displacement claim:** check whether few-shot prompting brings forgotten facts back in pruned models. This is cheap, about 0.3 GPU-hours.
- **Ablations:** no convexification, a single round, and fewer facts or levels in the curves. These are mostly CPU or cheap re-solves on existing curves.

**Compute (Dec 21, 2026):** a Lightning AI Studio is set up on CPU with the repo and the Modal versions of the main packages (torch 2.15.0, transformers 5.22.0, lm-eval 0.4.13, numpy 2.4.6). The LP solver reproduces kpa3mix10 and kpaU2 exactly there. The Llama weights are downloaded there. `runner.py` still depends on Modal. For the SparseGPT transfer test, `scripts/sparsegpt_transfer.py` runs without Modal: it prunes with the OWL and kpaU4m12 schedules and measures recall, C4 loss and perplexity against the saved uniform SparseGPT run. It passed a CPU test on a tiny random model, including resuming after an interruption, and its scoring reproduces the saved Wanda numbers. The real run took 10 minutes for both models on an RTX Pro 6000.

### 4. Writing

**Status (Dec 21, 2026):** the paper's abstract, introduction, Related Work and Methodology sections are drafted and pushed to Overleaf (Nathan-HallPrune). None of them has been compiled yet. The introduction cites 16 new references, entered by hand in the inline bibliography, and cites ATP and Perturbation-Absorption as prior reports that early-layer error compounds. The abstract leads with kpaU4m12 (from uniform): 60% recovery vs 24% for OWL at matched perplexity, MMLU 60.7 vs 57.8, zero-shot 65.9 vs 64.7, and states that QA-fitted curves trade the MMLU gain for TriviaQA (47.2 vs 41.2). **This abstract is now out of date (Dec 28, 2026):** it covers Llama only and says MMLU and the zero-shot average improve, so it should use the main claim above instead. The title is still template text, and the setup, diagnosis, results, limitations and conclusion are missing.

A checked citation list for the introduction and related work is in [related_work.md](related_work.md) (Dec 20, 2026). It flags two papers we hadn't covered: ATP (arXiv 2502.14770) and Perturbation-Absorption (arXiv 2606.15161). Both already report that early-layer error compounds, which narrows the novelty of the diagnosis. ATP should be added as a baseline.

1. Core figures: exchange-rate curves (fact vs C4 slope per group), the recovery-vs-perplexity frontier, and the subject-token error that compounds by layer.
2. Draft the paper around three claims: the diagnosis, the method, and the negative results on per-layer objective fixes.
3. Pick a target. The current results are enough for a workshop paper that reports the Qwen benchmark drop openly. A main conference needs at least a third model and a second sparsity.
