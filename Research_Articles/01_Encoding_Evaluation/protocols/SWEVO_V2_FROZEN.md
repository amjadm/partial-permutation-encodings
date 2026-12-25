# Swarm and Evolutionary Computation extension: frozen protocol v2

Frozen by the article lead on 14 September 2026 after review of 66 development runs (330,000 scored proposals) and the expanded 31-test suite. This is an internal prospective archive, not external preregistration. The lead authorizes the research-code agent to finish the implementation checks specified below, archive code/source hashes, run training, freeze/hash the selected sigmas, and then execute and analyze the complete final study without another permission step. No held-out performance result may change the plan. Historical v1 protocols and results remain unchanged.

The development run took 20.78 seconds sequentially, with individual 5,000-proposal runs ranging from 0.043 to 0.741 seconds. The estimate supports this protocol with four worker processes and one BLAS thread per worker. Timing is a feasibility estimate on a shared host. The retained development evidence is in `runs/v2_smoke_5000_20260914/`. All development records are excluded from final inference.

## Research questions

1. Does the relative performance of the block, lexicographic and random-key encodings persist across CMA-ES, differential evolution and particle swarm optimization?
2. How does the comparison change with selection fraction, instance size, public routing geometry and evaluation budget?
3. What do stronger established search baselines, numerical accessibility and repeated-candidate diagnostics reveal about the practical value and limits of these wrappers?

The extension does not propose a new encoding or algorithm. Precision, dimension, boundary handling, initialization and search operators are properties of the evaluated wrappers; no isolated causal effect of locality is assumed.

## Data

Generated directed-path family: n=12,20,50,100; k=max(1,floor(r*n+0.5)) for r=0.25,0.5,1.0. Twelve fresh physical instances per n, IDs 400..411 in a distinct v2 namespace. The same physical instance is reused across k, which must be preserved in pooled uncertainty calculations. Only n12 receives an exact DP optimum. Larger paths use the bounded original objective, without an unproved optimality label.

Public EUC_2D TSPLIB95 sources: eil51, berlin52, st70, eil76, pr76, rat99, kroA100, rd100, eil101, lin105, pr107, ch150. Verify headers and dimensions. Original node1 is the depot; n=original dimension minus1 customers. Use the same half-up k rounding for the three customer fractions. Distances are floor(sqrt(dx^2+dy^2)+0.5), following TSPLIB's integer EUC_2D convention. Normalize length by (k+1) times the maximum edge distance of the complete physical instance. Retain raw integer length as well.

Only the full-customer condition inherits the corresponding published TSP optimum. Partial-customer conditions are declared adaptations with unknown optima. Retain exact original files, download URLs, retrieval dates, SHA256 hashes, original node IDs and published optimum sources. Successful parser verification does not mean that a 150-city optimum was independently solved.

## Algorithms and resource accounting

Eleven methods: CMA-ES, DE/rand/1/bin and constricted global-best PSO each crossed with block/lex/key; plain BRKGA; and discrete ILS. BRKGA and ILS are established reference methods rather than a comprehensive state-of-the-art survey. All nine continuous methods use population size 40 and periodic reflection, y=x mod 2 if x mod 2<=1, otherwise y=2-(x mod 2). Their optimizer-state conventions remain explicit:

- CMA-ES uses pycma4.4.4, default adaptation/stopping rules and the training-selected initial sigma. It evaluates the reflected proposal and passes the raw proposal with its fitness to the optimizer. A stop triggers a recorded restart at a uniform genotype center; the restart center itself is not scored. Draw a full population before evaluating the remaining budget prefix, to preserve checkpoint behavior across stopping budgets; an incomplete final population is not passed to tell. Unscored draw tails do not consume a scored-proposal budget.
- DE/rand/1/bin uses F=0.8, CR=0.9, distinct donors excluding the target, one forced crossover coordinate, sequential immediate replacement on no-worse fitness, and stores the reflected trial.
- Global-best PSO uses chi=0.729843788, c1=c2=2.05, independent initial velocities U[-0.1,0.1], sequential particle updates, no-worse personal/global-best replacement, periodic position reflection and corresponding velocity-sign reversal.
- Plain BRKGA uses population 100, elite fraction 0.20, mutant fraction 0.10 and elite-parent allele probability 0.70. One parent is elite and the other nonelite; no local search or adaptive extension is added.
- ILS uses randomized first-improvement swap, insertion, inclusive segment reversal and membership-replacement neighborhoods. A fully exhausted neighborhood establishes a local optimum relative to those moves. At a local optimum, apply max(2,round(0.1*k)) randomly selected valid internal moves and score the resulting compound perturbation once. Each tested neighbor is scored; internal perturbation moves do not query the objective. Maintain the overall incumbent separately from the perturbed current solution. The round operation here is Python nearest-even rounding and differs from the explicitly half-up k selection rule.

All source-code files and relevant dependency versions must be hashed before training/final evaluation. The code manifest will identify the exact implementation of these choices.

Ten algorithm seeds per instance/method/cardinality. Attempt to encode the same physical initial candidate across methods; record the actually decoded initial candidate and whether scalar finite precision changes it. Do not assert exact physical coupling at ranks where it fails. Main labeling is identity; existing v1 relabeling evidence remains separate.

Every newly scored proposal consumes the budget, including invalid scalar proposals, duplicates, initialization, local-search neighbors and perturbation candidates. Valid decoded proposals always call the objective. Copied BRKGA elites retain their existing fitness; they are not new proposals. Invalid decoder proposals receive a recorded noncompetitive optimizer fitness and are counted separately from valid objective calls. Do not describe this design as equal valid-objective-call budgets unless retained records establish equality.

Main budget: 5,000 scored proposals; checkpoints 1,100,500,1,000,2,000,5,000. A predetermined longer-budget arm covers eil51,rd100,ch150 at 50% and100% customer selection, all eleven methods and ten seeds, with 10,000/20,000 checkpoints. Its5,000-proposal prefixes supply its main comparison rows; do not count those prefixes as independent runs. Checkpoints are correlated observations from one run, not independently tuned stopping-budget experiments. This fixes 19,800 final independent stochastic runs: 180 physical-instance/cardinality conditions times 11 methods times 10 seeds. Of these, 660 runs use 20,000 proposals and the others 5,000, for 108,900,000 scored proposals. The 660 longer trajectories contribute 5,000-prefix records rather than duplicate main runs.

## Parameter selection

Use the fixed DE, PSO and BRKGA settings above, derived from established algorithm variants; these settings are not claimed optimal for the tested problems. CMA initial-scale selection uses a separate generated training namespace, IDs 1000..1002, seeds 100/101, n12/50/100 at half selection, five sigma choices 0.001/0.01/0.05/0.15/0.3, and 1,000 proposals. Select one sigma per encoding by equal-condition mean normalized training objective, with ties within 1e-12 resolved in favor of the largest sigma. This requires 270 training runs and 270,000 scored proposals:3 sizes times 3 instances times 2 seeds times 5 sigmas times 3 encodings. Population size is 40. The selected sigma for each encoding is shared across all final sizes and both problem families. Never choose parameters using public or held-out outcomes. This is limited generated-domain CMA tuning, not equivalent tuning effort across every algorithm; state that limitation. Freeze and hash the choices before final evaluation.

## Random streams and archive order

BASE is the retained base namespace 0xA01E2026. Generated path data use [BASE,200,n,instance_id]; initial physical candidates use [BASE,210,family_id,n,k,instance_id,seed]; optimizer streams use [BASE,80,method_id,family_id,n,k,instance_id,seed,label_id]. Explicit method/family ID maps are frozen in the source manifest. Main algorithm seeds are 0..9 and label_id=0. Training uses IDs 1000..1002 and seeds 100/101; final generated instances use IDs 400..411. TSPLIB source IDs follow the named list order. Bootstrap seed 2026091401 is fixed; exact sign-flip inference has no sampling seed.

Archive the source manifest, retained data-source manifest and this protocol hash first; complete training next; write and hash the selected-sigma file before creating or evaluating final generated instances. The main runner must verify all frozen hashes and retain its invocation/environment record. A scientific or implementation amendment must be dated and state whether any final outcomes were already available.

## Primary analysis

Twelve paired contrasts at the 5,000-proposal checkpoint: block-minus-key and lex-minus-key within each of the three continuous optimizers, separately on (a) generated path n12,k6 and (b) the public50%-selection arm. Each comparison uses twelve physical-instance means, averaging the ten algorithm repetitions first. Public instances are a purposive benchmark collection; inference is conditional on this suite and does not establish a random sample of all routing problems.

For each contrast retain individual paired differences, mean difference,10,000-resample percentile bootstrap 95% interval, and an exact two-sided sign-flip test over 2^12 sign assignments. Apply Holm correction to the one family of 12 primary tests. Report the sign-flip symmetry assumption and the small physical sample count. Bootstrap intervals are pointwise unless explicitly adjusted; do not treat an unadjusted interval as simultaneous significance evidence.

All remaining sizes, cardinalities, budgets, optimizer interaction differences and baseline comparisons are exploratory. Report condition-level seed-averaged objectives, full-TSP relative optimality gaps where justified, per-instance method ranks with ties, convergence, timing, valid-call counts, numerical events and duplicate rates. Aggregate equal-weight physical-instance effects while preserving all k and seed dependence within each resampled physical source. Do not rank methods by raw costs pooled across unrelated objective scales.

Retain failed runs and reasons. Report incomplete accounting, non-finite outcomes and missing pairs explicitly. Do not silently drop failed methods or conditions. Resolve any implementation defect in an archived amendment and rerun affected planned conditions; do not alter the method set or benchmark set in response to a disappointing result.

## Verification and deliverables

Verify decoders, budgets, random streams, reflection, common checkpoint consistency across stopping budgets for all 11 methods, partial final populations, BRKGA elitism/crossover, validity of ILS moves and perturbations, TSPLIB distances/depot indexing, and exact small controls with independent oracles. Re-evaluate every retained best candidate and every checkpoint incumbent from stored physical data, including 5,000-prefix incumbents from 20,000 runs. Store checkpoint timing and counters; do not pair a 5,000-prefix value with a 20,000-final tuple, runtime or duplicate count. Check monotone traces, every planned row and checkpoint, source/protocol hashes, and training/test separation. Preserve code and environment versions, commands, test output, raw runs, raw instances and convergence traces.

After execution, produce a computational report, paired-statistics tables, interpretable figures and a revised manuscript in the author's recorded writing style. Report unexpected and negative results. Existing uncertainty about exact correspondence to the author's published 2022 encoding must remain visible until the full source has been verified.
