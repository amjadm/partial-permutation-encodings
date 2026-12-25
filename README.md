# How rank and random-key encodings affect the selection and ordering of objects

Research data and analysis code by Amjad AbuHassan, An-Najah National University. Download the tagged source archive or clone this repository and work in the repository root. Use Python 3.12 with the versions in Research_Code/01_Encoding_Evaluation/requirements.txt. The stored results can be audited with NumPy and the standard library. Run from the extracted root.

```sh
set -e
a=Research_Articles/01_Encoding_Evaluation
c=Research_Code/01_Encoding_Evaluation
shasum -a 256 -c SHA256SUMS
python3 audit.py "$a"
python3 "$c/shares_20261225/verify.py" "$a/shares_20261225"
```

The audit reconstructs the sign tests and adjustments from paired differences or endpoint summaries, the benchmark means from 5,000-call records and the attribution intervals from path means. The second command reconstructs estimates from terminal checkpoints. The 24-path resampling preserves the three optimizers together. All estimates are conditional on the two specified orders and reference maps.

## File guide

The protocols directory records the sequence of studies. The runs directory contains pilot diagnostics, initial small-instance validation, benchmark training and evaluation (v2), and the fixed versus tuned rank-order study. The main benchmark file main_5000_runs.csv includes the prefixes of longer trajectories. Do not count those prefixes as extra runs. The unit is the physical source. Smaller best_value or mean cost is better. Ratios refer to selection fractions. A gap requires a known optimum.

The enhancement directory contains rank-order and retained-data summaries. The three dated directories for dimension, geometry and shares contain subsequent interventions. Each raw JSON shard covers one path, repetition and optimizer. A checkpoint is a cumulative observation from a trajectory. For shares, S denotes one scalar, P a scalar padded to twelve inputs and K keys. N denotes natural labels, F the global shuffle and H the within-first-object shuffle. The reported change is the cost before an intervention minus the cost after it. See protocols/SHARES_20261225.md for equations and seed conventions.

The dimension experiment stores path arrays and map hashes. Generate its permutations using generate_permutation(path_id, repetition) in dimension_20261225/study.py. For example, to rerun the attribution experiment under an unused output directory with project dependencies installed, run

```sh
python3 "$c/shares_20261225/run.py" fresh
python3 "$c/shares_20261225/analyze.py" fresh
python3 "$c/shares_20261225/verify.py" fresh
cmp fresh/contributions.csv "$a/shares_20261225/contributions.csv"
```

## External inputs

The 12 public TSPLIB95 inputs are identified in v2/sources/TSPLIB_METADATA.json. The official archive is available from https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/ALL_tsp.tar.gz. Run python3 restore.py /path/to/ALL_tsp.tar.gz to recreate the selected routing files and the original benchmark instance records. This requires the original archive version identified by SHA-256. The deposited records omit third-party city coordinates. Check the provider's terms before reuse. No publisher articles, external software libraries or machine-specific environment dumps are bundled.

Use a fresh extraction for analysis that writes outputs. The package contains computational inputs and results, not a copy of the original working environment. Older development commands may refer to local archives. The self-contained checks above operate on deposited outputs.
