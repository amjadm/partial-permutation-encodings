# Prospective targeted rank-order and tuning study

Recorded 26 September 2026 after the v1/v2 results were known, before any new training or evaluation outcomes. This is a new follow-up study, not an amendment to the earlier frozen protocols. No historical experiment is rerun or replaced.

## Questions and competing explanations

The first question is whether the structured ordering of a scalar rank helps search relative to a random ordering of the same candidate universe. The null comparison is no mean difference in final objective. A lower structured-rank objective would support a useful effect of rank organization under the stated optimizer; an equal or worse result would not. The intervention fixes dimension, rank count, boundary map, precision regime, intended initial physical tuple, optimizer configuration and evaluation budget. It changes the assignment of physical candidates to scalar positions, including neighborhood relationships and the numerical location of the common start. It does not isolate a particular locality metric.

The second question is whether scalar-versus-key deficits persist after equal candidate-count and evaluation-budget tuning of the tested continuous combinations. A persisting deficit would show that the earlier unequal tuning is not necessary for that result on this new small-instance distribution. It would not resolve the effective-dimensionality difference or establish globally optimal parameter settings.

## Data and independent streams

Use the directed-path objective of Equation (4), n=12,k=6, M=665,280. This condition avoids large-rank binary64 resolution loss; all initial scalar tuples must be preserved, and all integer ranks must pass normalized encode/decode verification before performance runs. Training uses six fresh instances; evaluation uses twelve fresh instances. Use IDs 260926001 through 260926006 for training and 260926101 through 260926112 for evaluation, after checking disjointness from prior archives. Retain generated costs and checksums. Neither test objectives nor test algorithm outcomes may inform selection.

Before evaluating any objective, generate one uniform random permutation of range(M) per instance using NumPy's recorded generator/version and SeedSequence([20260926,1101,stage,index]), where stage=0 for training and 1 for evaluation and index starts at zero within stage. Save and hash the arrays. Scrambled scalar rank q decodes as lexicographic_unrank(permutation[q]); the inverse permutation encodes the common initial tuple. Scramble generation is independent of objective and optimizer streams. Fix fresh objective streams using SeedSequence([20260926,1102,stage,index]); use the existing objective construction with that supplied generator. Use independent initializer/optimizer streams identified by [20260926,1103 or 1104,stage,index,seed,optimizer,encoding,configuration]. Document integer optimizer/encoding identifiers in the execution manifest. The common physical initial tuple stream excludes optimizer, encoding and configuration. Identical configuration/instance/seed combinations in two reporting arms must reuse the same trajectory. All random-stream conventions are part of the frozen execution source.

## Methods and tuning

Cross block, lexicographic, random keys and scrambled scalar with CMA-ES, DE/rand/1/bin and constricted global-best PSO. Retain v2 population 40, nearest-even normalized scalar decoding, periodic reflection, initialization construction, tie acceptance, restart and proposal accounting. Make parameter overrides in separately archived enhancement code; do not modify frozen v2 execution files.

Each of the twelve combinations receives exactly five configurations, six training instances, three seeds (0,1,2), and 5,000 scored proposals per run. This gives 1,080 training runs and 5.4 million proposals. Tuning and testing use the same final budget. Candidate grids are:

| Optimizer | Five candidates | Fixed parameters |
|---|---|---|
| CMA-ES | sigma=0.001,0.01,0.05,0.15,0.3 | v2 population and adaptation |
| DE | F=0.2,0.4,0.6,0.8,1.0 | CR=0.9 |
| PSO | phi=4.05,4.1,4.2,4.4,5.0 | c1=c2=phi/2; chi=2/(phi-2+sqrt(phi^2-4phi)); initial velocities uniform [-0.1,0.1] |

Select the lowest mean final objective after averaging seeds within each training instance and weighting all six instances equally. A tie within 1e-12 favors the earliest listed candidate. Archive every training outcome and hash the selected configurations before held-out performance execution. Equal effort applies to these finite one-parameter grids, not to equivalent coverage of the algorithms' complete parameter spaces.

## Held-out arms and resource bounds

Evaluation uses twelve instances and ten seeds (0 through 9), 5,000 scored proposals per run.

1. Fixed-configuration arm: sigma=0.15 for all CMA representations; F=0.8,CR=0.9 for all DE representations; phi=4.1 with the above chi rule for all PSO representations. This arm isolates rank-order intervention within each optimizer without retuning the control differently.
2. Tuned arm: the independently selected configuration for each combination. Reuse a fixed-arm trajectory whenever the selected configuration is identical, rather than run it twice.
3. ILS reference: the v2 implementation and parameters, one run per evaluation instance/seed. This is an untuned discrete reference and is excluded from equal-tuning claims.

The two continuous arms require at most 2,880 distinct runs / 14.4 million proposals. ILS adds 120 runs / 0.6 million proposals. Including training, the upper bound is 4,080 runs / 20.4 million proposals; overlap reuse reduces it. Use bounded resumable execution, at most four workers and one numerical-library thread per worker. Do not extend budgets or grids after seeing results.

Retain checkpoints at proposals 1,100,500,1,000,2,000,5,000, actual initial/final/best physical tuples, feasibility, duplicate tuples/subsets, objective and decoder timing, optimizer settings and failures. Every repeated valid proposal consumes one objective call; copied/reused records are not new calls. Report wall time descriptively on the recorded host. No inferred equal-time crossings or interpolation of unobserved objective values.

## Primary analysis

Average seeds within each physical instance. The independent unit is the physical instance together with its independently generated scramble, not a seed. Twelve prespecified contrasts form one Holm family:

- Fixed arm: block minus scrambled scalar and lexicographic minus scrambled scalar within CMA-ES, DE and PSO (six contrasts).
- Tuned arm: block minus keys and lexicographic minus keys within CMA-ES, DE and PSO (six contrasts).

Report paired mean differences, pointwise percentile 95% bootstrap intervals from 10,000 resamples (base seed 2026092601 plus contrast index), all 4,096 assignments for exact two-sided sign-flip tests, and Holm-adjusted p-values across all twelve contrasts. Sign-flip inference assumes null sign symmetry. Contrasts are ordered CMA,DE,PSO with block then lex within each arm, fixed before tuned. Report raw p-values as well, win/tie/loss at tolerance 1e-12, individual instance means, and leave-one-instance-out mean ranges. Do not interpret a nonsignificant contrast as equivalence.

Other comparisons, including tuned scalar versus scramble, fixed versus tuned performance, ILS, training ranks, checkpoint curves and duplicate/progress associations are exploratory. Average source effects before aggregation; do not pool individual seeds as independent instances. Report every prespecified contrast including negative or inconclusive findings. Scramble randomization and instance effects are jointly sampled; one scramble per source cannot separately estimate those variance components. Any computed path optimum must be verified by an objective witness and remains an ancillary metric.

## Verification and stopping

Before performance execution, verify source-example correspondence separately; validate scrambled permutation/inverse coverage, all small-space normalized ranks, identical physical initialization, configuration overrides, reflection/accounting and deterministic reuse. Freeze execution source and test log checksums. A failed verification prevents launch until fixed and documented. During execution, preserve failures and stop on systematic invalid decoding, missing grid cells or accounting mismatch. Resume only missing work using stable run identities. Any scientific design change requires a separately dated amendment before dependent outcomes. Re-evaluate retained incumbents and reconcile budgets before accepting final analysis. No new experiment is selected merely because it improves significance.
