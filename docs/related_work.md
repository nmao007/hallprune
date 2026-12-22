# Related work and novelty map (2026-11-28)

Scope: prior work close to knowledge-priced sparsity allocation (fact-damage curves per attention/MLP group, solved as an LP under C4 and WikiText loss constraints) and to the diagnosis of where pruning loses facts.

Coverage: Dart and the agent-guided pruning paper were read in full. Everything else was checked through abstracts and search summaries only. Verify details before citing.

## Verdict

No paper found allocates sparsity by directly measured fact-recall damage, under an explicit perplexity constraint, compared against OWL at matched perplexity. The LP machinery is not new. The objective, the constraint setup and the mechanistic diagnosis are the contribution.

## Closest work

### 1. Pruning loses facts (finding is prior)
- **Jin et al., ICLR 2024**: recall degrades beyond about 30% sparsity, while in-context learning survives 60-70%. Pruning FFN hurts more than pruning attention.
- **LLM-KICK (Jaiswal et al.) and Hoang et al., 2023**: knowledge collapses at small sparsity while perplexity barely moves. Hoang et al. argue knowledge is "displaced, not forgotten" and recoverable by prompting.
- **UniComp, 2026**: claims factual recall is the most robust capability under compression. This conflicts with our 38-43% loss on known facts (CounterFact, TriviaQA), probably because UniComp measures knowledge with multiple-choice tasks. The paper needs to address this.
- **Pruning Laws, 2025**: QA shows a cliff-like collapse beyond 40-50% sparsity.
- **Ours adds**: localization (early-layer MLPs; subject-token error starts modest locally and compounds by layer 4) and evidence that forgotten and kept facts have the same local error.

### 2. Layer-wise allocation methods (objective differs)
- **OWL** (activation outliers), **AlphaPruning** (weight spectra), **DSA** (discovered allocation formulas), **BESA** (block reconstruction), **LayerIF** (influence functions, task-specific scores, NeurIPS 2025), **Lua-LLM** (learned global allocation), **PALS** (activation percentiles), **LADDER** (greedy least-damage steps), **Maximum Redundancy Pruning**.
- All of these allocate by outliers, spectra, reconstruction error, LM loss or zero-shot accuracy. None of them optimizes a knowledge objective.

### 3. Sensitivity-database and budget solvers (machinery is prior)
- **SPDY and OBC** (Frantar and Alistarh): per-layer sensitivity profiles plus dynamic programming under a budget.
- **HAWQ-style mixed precision**: Hessian sensitivity plus an integer linear program.
- **EvoPress** (ICML 2025): shows that adding up per-layer errors fails because layers interact, then uses evolutionary search with KL fitness. This is the same failure our round 1 hit, which round 2 fixed by re-linearizing around OWL.
- **Baseline reviewers will ask for**: EvoPress with fact loss as its fitness, and possibly LayerIF with a knowledge validation set. Our advantages are cost (one sweep plus an LP) and interpretability (the exchange rates).

### 4. Knowledge-motivated pruning, 2026
- **Dart (arXiv 2601.22632)**: dynamic, structured, FFN-only pruning at inference time. Budgets come from activation-change sensitivity plus a fixed depth prior that protects early and late layers. It uses no fact metric and no perplexity constraint. Evaluation is zero-shot, MMLU, GPQA and MedMCQA, with OWL only in an appendix and not like-for-like.
- **Agent-guided pruning (arXiv 2601.09694)**: an LLM agent picks per-layer sparsity from Wanda scores and LM-loss gradients, rolling back if perplexity rises more than 15%. It evaluates on FreebaseQA and MMLU against N:M baselines only, on Qwen3 4B and 8B. Its allocation uses no knowledge signal.

### 5. Allocation for truthfulness
- **TPLO, "Pruning Weights but Not Truth"** (EMNLP Findings 2025, arXiv 2509.00096): modifies OWL's allocation to favour layers with truth-discriminative probe features. This is the closest "allocation for a non-perplexity property", but it targets lie-detection probes using a heuristic. Cite it alongside our negative HallPrune results (truth and oracle subspaces gave no gain).
- **SliMOO, 2026**: multi-objective evolutionary depth pruning using task-wise layer importance, including knowledge reasoning. Depth pruning, not sparsity allocation.

### 6. Mechanism
- **Geva et al. 2023, Meng et al. (ROME)**: subject enrichment happens in early MLPs at subject tokens, and attention moves it to the last token.
- **Ours**: consistent with these. New is linking the mechanism to pruning: local error is slightly higher at subject tokens but compounds, so per-layer objective fixes (subject-token Hessian, truth subspaces) fail and allocation is the right lever.

## Claims that look novel
1. **Knowledge-priced allocation**: measured fact-damage curves solved under C4 and WikiText constraints. At the same perplexity as OWL, it doubles OWL's recovery of forgotten facts on CounterFact (49.6% vs 23.6%). It also beats OWL on TriviaQA (10.3% vs 2.1% recovery), MMLU (+1.9 points) and the 7 zero-shot tasks, and ties on NQ-open.
2. **The exchange-rate diagnosis**: early MLPs are about 25 times steeper on fact loss but only about 3 times steeper on C4 loss. That explains why allocation driven by perplexity or outliers under-protects facts.
3. **Why local fixes fail**: truth subspaces, oracle subspaces and the subject-token Hessian all fail, which points to propagation rather than per-layer error.

## Where novelty is thin
- The solver (SPDY, OBC, EvoPress, HAWQ lineage).
- "Protect early layers" (Dart, OWL's typical pattern).
- The broad finding that pruning hurts facts (Jin et al., LLM-KICK).

## To do
- Add an EvoPress baseline with fact-loss fitness (or argue cost and interpretability).
- Reconcile with UniComp's "knowledge is robust" claim, and with Hoang et al.'s displacement claim.

## Sources
- Jin et al., Fact Recall Deteriorates before In-Context Learning: https://arxiv.org/abs/2310.04680
- LLM-KICK: https://arxiv.org/abs/2310.01382
- Do Compressed LLMs Forget Knowledge?: https://arxiv.org/abs/2310.00867
- UniComp: https://arxiv.org/abs/2602.09130
- Pruning Laws for LLMs: https://arxiv.org/abs/2504.04342
- Dart: https://arxiv.org/abs/2601.22632
- Agent-guided adaptive pruning: https://arxiv.org/abs/2601.09694
- TPLO, Pruning Weights but Not Truth: https://arxiv.org/abs/2509.00096
- EvoPress: https://arxiv.org/abs/2410.14649
- SPDY: https://arxiv.org/abs/2201.13096
- AlphaPruning: https://www.stat.berkeley.edu/~mmahoney/pubs/neurips-2024-alphapruning.pdf
- LayerIF: https://arxiv.org/abs/2505.23811
- Lua-LLM: https://papers.neurips.cc/paper_files/paper/2025/hash/b2c39fe6ce838440faf03a0f780e7a63-Abstract-Conference.html
- PALS: https://arxiv.org/abs/2607.07557
- LADDER: https://arxiv.org/abs/2610.28773
- Maximum Redundancy Pruning: https://arxiv.org/abs/2503.18377
- SliMOO: https://arxiv.org/abs/2610.27812
- Dissecting Recall of Factual Associations: https://arxiv.org/abs/2304.14767
- Is C4 Optimal for Pruning?: https://arxiv.org/abs/2410.07461

---

# Citation list for the introduction and related work (Dec 20, 2026)

Every paper below was checked on arXiv by ID, and its abstract was read before it went on this list. Four papers aren't on arXiv: DSA, LSA, Natural Questions and HiGHS. Those were checked on the venue's page instead. Claims are written from the abstracts only. Read a paper's full text before you cite it for anything more specific than what is written here.

★ = must cite. The rest are optional and depend on space.

## Introduction

**Pruning LLMs and why perplexity isn't enough**
- ★ SparseGPT, Frantar and Alistarh 2023 ([2301.00774](https://arxiv.org/abs/2301.00774)). One-shot pruning to 50–60% with almost no change in perplexity. This is the "perplexity barely moves" starting point.
- ★ Wanda, Sun et al. 2023 ([2306.11695](https://arxiv.org/abs/2306.11695)). Scores each weight by |W| times its input's activation, within each output row, with no weight update. Our pruner, and the reason nested masks work.
- ★ LLM-KICK, Jaiswal et al., ICLR 2024 ([2310.01382](https://arxiv.org/abs/2310.01382)). Perplexity hides losses on knowledge-intensive tasks, sometimes at only 25–30% sparsity.
- ★ Jin et al., ICLR 2024 ([2310.04680](https://arxiv.org/abs/2310.04680)). Removing more than 30% of a model's size hurts fact recall, while in-context ability survives 60–70%. This holds for pruning and for training smaller dense models. The full text also shows that pruning feed-forward layers hurts fact recall more than pruning attention, so the MLP part of our diagnosis isn't new; the depth and subject-token parts are.
- ★ Hoang et al. 2023 ([2310.00867](https://arxiv.org/abs/2310.00867)). Asks whether compression erases knowledge or displaces it, and finds prompting recovers more than re-training. Our forgotten-fact counts speak to this question.
- Dutta et al. 2024, "Accuracy is Not All You Need" ([2407.09141](https://arxiv.org/abs/2407.09141)). Compressed models flip many answers even when accuracy matches. Supports scoring paired wins and losses against OWL, not just accuracy.
- Hong et al. 2024, Decoding Compressed Trust ([2403.15447](https://arxiv.org/abs/2403.15447)) and Xu et al. 2024, Beyond Perplexity ([2407.04965](https://arxiv.org/abs/2407.04965)). Pruning at 50% degrades trustworthiness and safety in ways perplexity doesn't show. Cite in one sentence on what perplexity misses.

**Facts live in early and middle MLPs**
- ★ Geva et al. 2021, FFN key-value memories ([2012.14913](https://arxiv.org/abs/2012.14913)). The MLPs act as key-value memories.
- ★ Meng et al. 2022, ROME ([2202.05262](https://arxiv.org/abs/2202.05262)). Recall runs through middle-layer MLPs at subject tokens. Also the source of CounterFact, so cite it for the dataset too.
- ★ Geva et al. 2023, Dissecting Recall ([2304.14767](https://arxiv.org/abs/2304.14767)). The last subject token is enriched by early MLPs, then attention extracts the attribute. This is the mechanism behind our diagnosis.
- Petroni et al. 2019, LAMA ([1909.01066](https://arxiv.org/abs/1909.01066)). LMs as knowledge bases, which is why lost facts matter.
- Dai et al. 2021, Knowledge Neurons ([2104.08696](https://arxiv.org/abs/2104.08696)) and Meng et al. 2022, MEMIT ([2210.07229](https://arxiv.org/abs/2210.07229)). Optional extra localization work.
- Hase et al., NeurIPS 2023, "Does Localization Inform Editing?" ([2301.04213](https://arxiv.org/abs/2301.04213)). Where a fact is localized doesn't predict the best layer to edit. Cite this as a caveat: we measure damage directly instead of trusting localization, and our "same local error for forgotten and kept facts" result is in the same spirit.

## Related work

**1. Knowledge loss under compression**
- The ★ papers above (Jin, LLM-KICK, Hoang).
- ★ UniComp, von Rad et al. 2026 ([2602.09130](https://arxiv.org/abs/2602.09130)). Its abstract claims a "knowledge bias": factual recall is largely preserved while reasoning degrades. This directly contradicts us, so it must be addressed. Confirmed in the full text (Dec 21, 2026): its knowledge score uses MMLU and ARC, both multiple choice.
- Pruning Laws, Sengupta et al. 2025 ([2504.04342](https://arxiv.org/abs/2504.04342)). Scaling relations predict when a pruned model can't recover.
- Salim et al. 2026 ([2610.15574](https://arxiv.org/abs/2610.15574)). In structured pruning, instruction-following collapses before knowledge does, and much of the in-domain loss isn't knowledge loss. A useful counterpoint, but it is structured pruning with recovery training.
- Yamaguchi et al. 2026 ([2607.01444](https://arxiv.org/abs/2607.01444)). Expert pruning in MoE models raises hallucination risk at extreme ratios. Optional.

**2. Layer-wise sparsity allocation (the main competitors)**
- ★ OWL, Yin et al., ICML 2024 ([2310.05175](https://arxiv.org/abs/2310.05175)). Sets sparsity from activation outliers. Our main baseline.
- ★ AlphaPruning, Lu et al., NeurIPS 2024 ([2410.10912](https://arxiv.org/abs/2410.10912)). Sets sparsity from the heavy-tail shape of weight spectra.
- ★ ATP, Huang et al. 2025, "Determining Layer-wise Sparsity … Through a Theoretical Perspective" ([2502.14770](https://arxiv.org/abs/2502.14770)). **New and close to us.** It names "reconstruction error explosion": errors from early layers spread and grow in later ones. Its fix is sparsity that rises with depth in an arithmetic progression. This overlaps our compounding-error diagnosis. The difference: it is perplexity-driven and has one hyperparameter, while we measure what is specific to facts. Our early_step baseline is a similar hand-made shape, and ATP should probably be run as a baseline.
- ★ Jing et al. 2026, Perturbation-Absorption ([2606.15161](https://arxiv.org/abs/2606.15161)). **New and close to us.** Controlled perturbations show early layers amplify error and later layers absorb it. It corrects OWL and AlphaPruning to account for this. This supports our end-to-end versus local finding, and it narrows how novel that part can be called. Cite it as agreeing evidence.
- ★ LADDER, Cuadrado Ávila et al. 2026 ([2610.28773](https://arxiv.org/abs/2610.28773)). Greedy allocation by the least end-to-end damage per removed weight, producing nested masks. Close in machinery (damage-driven, nested), but the objective is LM quality and the solver is greedy, not an LP with separate constraints.
- DSA, Li et al., NeurIPS 2024 ([proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/file/ff997469ac66cf893c4183efeb22212a-Paper-Conference.pdf)). Evolutionary search over formulas that turn per-weight scores into layer sparsities.
- BESA, Xu et al., ICLR 2024 ([2402.16880](https://arxiv.org/abs/2402.16880)). Learns sparsity per layer in a differentiable way, from each block's reconstruction loss.
- DLP, Chen et al. 2025 ([2505.23807](https://arxiv.org/abs/2505.23807)). Layer importance from weights plus activations.
- LSA, Yang et al., ICLR 2026 ([poster](https://iclr.cc/virtual/2026/poster/10006617)). Layer importance from the minimal linear reconstruction error at 50% removal; beats OWL and DLP. Not on arXiv.
- Maximum Redundancy Pruning, Gao et al. 2025 ([2503.18377](https://arxiv.org/abs/2503.18377)). Argues for non-uniform sparsity that depends on the pruning metric and leaves equal redundancy in every layer.
- PALS, Jamshidi et al. 2026 ([2607.07557](https://arxiv.org/abs/2607.07557)). Sets sparsity from the 99th percentile of activations, within ±5%. Gains on LLaMA-2 but little on LLaMA-3-8B, and gradient-based allocation did worse than random. Worth citing: it shows allocation gains in perplexity are small on Llama-3, which makes our fact gains stand out.
- LayerIF, Askari et al. 2025 ([2505.23811](https://arxiv.org/abs/2505.23811)). Task-specific layer quality from influence functions. The data-driven competitor, since it could in principle be fed a knowledge validation set.
- AutoPrune, Kang et al. 2025 ([2511.15390](https://arxiv.org/abs/2511.15390)). An LLM designs the pruning algorithm and an adaptive allocation. Optional.
- LAMP, Lee et al., ICLR 2021 ([2010.07611](https://arxiv.org/abs/2010.07611)) and the ERK allocation in RigL, Evci et al. 2020 ([1911.11134](https://arxiv.org/abs/1911.11134)). Allocation in vision models before LLMs, for one sentence of history.

**3. Budgeted sensitivity solvers (where the LP comes from)**
- ★ SPDY, Frantar and Alistarh 2022 ([2201.13096](https://arxiv.org/abs/2201.13096)). Per-layer sensitivity scores plus dynamic programming under a speedup budget.
- ★ EvoPress, Sieberling et al., ICML 2025 ([2410.14649](https://arxiv.org/abs/2410.14649)). Shows layer errors aren't independent, so pruning more can even help, and uses evolutionary search. This motivates our trust region and repeated rounds.
- HAWQ, Dong et al. 2019 ([1905.03696](https://arxiv.org/abs/1905.03696)) and HAWQ-V3, Yao et al. 2020 ([2011.10680](https://arxiv.org/abs/2011.10680)). Hessian sensitivity plus an integer linear program, for mixed-precision quantization. The same "sensitivity table, then solver" idea.
- OBC, Frantar and Alistarh 2022 ([2208.11580](https://arxiv.org/abs/2208.11580)). An exact Optimal Brain Surgeon at scale; the background for SparseGPT.
- SparseLLM, Bai et al. 2024 ([2402.17946](https://arxiv.org/abs/2402.17946)). Global pruning split into coordinated subproblems. Optional.

**4. Pruning with knowledge or truthfulness in mind**
- ★ TPLO, Fu et al., EMNLP Findings 2025 ([2509.00096](https://arxiv.org/abs/2509.00096)). Changes OWL to protect layers that matter for lie-detection probes. The closest "allocate for something other than perplexity" paper. Also cite it next to our negative truth-subspace results.
- ★ Agent-guided pruning, Kodathala et al. 2026 ([2601.09694](https://arxiv.org/abs/2601.09694)). An LLM agent picks per-layer sparsity, with factual QA as its motivation. Its signals are Wanda and gradient scores, not measured fact damage.
- DART, Tyagi et al. 2026 ([2601.22632](https://arxiv.org/abs/2601.22632)). Dynamic pruning of MLP "knowledge neurons" at inference time. A different setting.
- SliMOO, Li et al. 2026 ([2610.27812](https://arxiv.org/abs/2610.27812)). Multi-objective search over task-layer importance, for depth pruning. Related to our finding that the fact objective decides what is kept.
- SKIM, Choi et al. 2026 ([2611.07558](https://arxiv.org/abs/2611.07558)). Pruning saliency weighted by token role, for agents. Similar in spirit to our subject-token Hessian. Optional.

**5. Calibration data (context for the subject-token Hessian result)**
- ★ Williams and Aletras 2023 ([2311.09755](https://arxiv.org/abs/2311.09755)). The choice of calibration data changes downstream results a lot.
- ★ Bandari et al. 2024, "Is C4 Optimal?" ([2410.07461](https://arxiv.org/abs/2410.07461)). C4 isn't optimal, and pre-training data may best keep pre-training knowledge.
- Xu et al. 2026 ([2606.03328](https://arxiv.org/abs/2606.03328)). No single calibration source keeps every capability; mixing sources helps. This parallels our finding that each objective keeps its own capability.
- MixCal, Williams et al. 2025 ([2502.18424](https://arxiv.org/abs/2502.18424)). In-domain calibration for specialized domains. Optional.

**6. Removing whole layers (depth pruning), for contrast**
- Gromov et al. 2024 ([2403.17887](https://arxiv.org/abs/2403.17887)). Deep layers can be removed with little QA loss, which suggests shallow layers store knowledge. Consistent with our early-layer finding.
- ShortGPT, Men et al. 2024 ([2403.03853](https://arxiv.org/abs/2403.03853)). Many layers are redundant.
- LLM-Pruner, Ma et al. 2023 ([2305.11627](https://arxiv.org/abs/2305.11627)). Structured pruning, for scope.

## Methods, datasets and tools
- Logit lens: nostalgebraist 2020, LessWrong blog post (no paper; cite the post). Tuned lens, Belrose et al. 2023 ([2303.08112](https://arxiv.org/abs/2303.08112)), which says the logit lens is brittle. That fits our note that it is only reliable in the second half of the network.
- CounterFact: Meng et al. 2022 (ROME, above).
- TriviaQA: Joshi et al., ACL 2017 ([1705.03551](https://arxiv.org/abs/1705.03551)).
- Natural Questions: Kwiatkowski et al., TACL 2019 ([Q19-1026](https://aclanthology.org/Q19-1026/)). For the NQ-open split, also cite Lee et al., ACL 2019 ([1906.00300](https://arxiv.org/abs/1906.00300)).
- MMLU: Hendrycks et al., ICLR 2021 ([2009.03300](https://arxiv.org/abs/2009.03300)).
- WikiText-2: Merity et al. 2016 ([1609.07843](https://arxiv.org/abs/1609.07843)). C4: Raffel et al., JMLR 2020 ([1910.10683](https://arxiv.org/abs/1910.10683)).
- lm-eval harness: Biderman et al. 2024 ([2405.14782](https://arxiv.org/abs/2405.14782)), plus the Zenodo software citation.
- HiGHS: Huangfu and Hall, Mathematical Programming Computation 2018 (doi 10.1007/s12532-017-0130-5). This is the paper usually cited for HiGHS. Check the HiGHS docs for the citation they prefer.
- The seven zero-shot tasks (BoolQ, RTE, HellaSwag, WinoGrande, ARC, OpenBookQA) each have their own paper. These haven't been checked yet.

## What this changes in the novelty claim
- **Compounding error isn't new as a phenomenon.** ATP (2502.14770) and Perturbation-Absorption (2606.15161) both report that early-layer error grows downstream. What is new here is that the compounding hits *facts* specifically, that subject tokens are where it happens, and that forgotten and kept facts have the same local error.
- **ATP is a cheap baseline we haven't run.** It is a single hyperparameter that protects early layers, close to early_step. It should go next to early_step at matched perplexity.
- **Don't cite 2505.03801 (Zhou et al., global rank and sparsity) for knowledge loss.** One search summary said it does, but its abstract is about low-rank plus sparse decomposition.
