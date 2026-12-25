# Active coordinates and assignment of sequences to ranks

25 December 2026. Prospective follow-up to Article 01, specified after the September studies and before any new performance measurements. Prior evidence remains separate.

## Identification strategy

We distinguish optimizer dimension (coordinates presented), active coordinates (each can affect the decoded tuple at some input), and the geometry of the partition of the search domain. We cannot vary the number of active inputs while keeping the function of those inputs identical. We therefore use complementary controls. Comparisons of rank assignments on identical grids hold the partition fixed. Regrouping digits keeps the ordered list of tuples fixed but changes how the optimizer can traverse it. Padding changes the optimizer dimension alone, conditional on each algorithm's treatment of unused variables. A shuffled output control for keys keeps the key cells and all numerical starts fixed.

Use n=12, k=6 and the directed-path cost in Equation 4. Write M=665280. The ordered factors (2,2,3,11,2,5,3,3,2,2,2,7) multiply to M. Group consecutive factors into one, six (4,33,10,9,4,14) or twelve coordinates. For radix b and reflected input x take min(b-1,floor(bx)), starting at zero. Read digits most significant first by successive multiply-add. Initialize each digit d at (d+0.5)/b. Equal-width cells remove endpoint bias. This changes the historical nearest-even scalar convention, so include the original scalar decoders as sensitivity controls. For a uniform continuous input every grid rank has probability 1/M. This is also true for ascending independent uniform keys by exchangeability in the absence of ties. Neither property requires adaptive proposals to be uniform.

For each dimension use block, lexicographic and scrambled lexicographic assignment. Draw one uniform permutation p of M ranks per path and repeat, independent of costs, shared across dimensions. Invert p for the common physical start. For keys use ordinary ascending keys and a control that maps the lexicographic rank of the decoded tuple through the same p. To preserve exactly the same key start, swap the images of the starting rank and the preimage of that rank in the key control only. This is uniform conditional on fixing that rank. Use identical ordinary key vectors for both. Include block and lex grids with the first coordinate active and eleven ignored coordinates initialized at 0.5 for the specified starting candidate. Include both historical one-coordinate ranks. Total 15 methods per optimizer. Scrambling is a diagnostic, with table storage and decoding overhead. It is not a proposed solver.

## Execution and accounting

Use 16 fresh independent paths (IDs 261225001 to 261225016), four repetitions per path, 5,000 scored calls each, 2,880 trajectories and 14.4 million calls. Use NumPy SeedSequence with namespace 20261225 and distinct integer tags for path, start, permutation, key tail and optimizer. Match the initial physical tuple across all methods for each path and repetition. Pair optimizer randomness within optimizer, path, repetition and presented dimension, without assuming identical draws after trajectories diverge. Keep the existing fixed settings from Section 5.8 for all methods (population 40, CMA-ES sigma 0.15, DE F 0.8 and CR 0.9, PSO phi 4.1). Use the existing reflection, tie, update and restart policies. No tuning or selection. Charge repeated evaluations and the initial point. Retain checkpoints at 1,100,500,1000,2000,5000, decoded best tuples, elapsed times, failures and unique tuple counts. Record map seeds and hashes and setup time separately. Archive code hashes and test results before execution. Use independent, resumable shards with at most four processes, one numerical thread each.

## Endpoints and analysis

Lower is better. At 5,000 calls average repeats within path, then use paired differences across 16 independent paths. For each optimizer predefine these nine contrasts in the stated direction.

1. Block minus lex at twelve active coordinates.
2. Block minus scramble at twelve active coordinates.
3. Lex minus scramble at twelve active coordinates.
4. Ordinary keys minus shuffled keys.
5. Block twelve minus block one (equal cells).
6. Lex twelve minus lex one (equal cells).
7. Block twelve minus ordinary keys.
8. Lex twelve minus ordinary keys.
9. Difference of differences (block twelve minus block one) minus (lex twelve minus lex one).

Use exact two-sided sign flips of path differences under independent null sign symmetry (all 65536 assignments, tolerance 1e-12 on absolute means), one Holm family of 27. Report pointwise 95% paired percentile bootstrap intervals with 10000 resamples, seed 20261226, path wins/ties/losses and leave-one-out ranges. No equivalence claim from failure to reject. Other results are descriptive, including six-coordinate grids, padding versus one active coordinate, historical scalar versus equal cells, timing and checkpoints. Decompose the same-sample scalar-minus-key gap algebraically into scalar-minus-padded, padded-minus-active-twelve, and active-twelve-minus-key terms using equal cells. Do not call these unique causal shares. Report adverse and null results.

## Verification

Test radix products, range, endpoints, all grid rank roundtrips, constructed starts including the key shuffle, permutation validity, inactive-coordinate invariance and active-coordinate sensitivity. Check run identifiers, full grid, initial coupling, budgets, monotone checkpoints and independently rescore stored incumbents from saved cost arrays. Halt inference on invalid or incomplete runs. Preserve failed attempts and document changes. No forced positive outcome. Interpret results only for these factorizations, settings and generated paths.
