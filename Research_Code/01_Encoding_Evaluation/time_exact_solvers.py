#!/usr/bin/env python3
"""Recompute and time every FINAL_V1 exact optimum independently of search."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from time import perf_counter

from encoding_eval.experiments import exact_optimum, generate_instance
from run_final import CONDITIONS, FINAL_IDS, TRAIN_IDS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for role, ids in (("training", TRAIN_IDS), ("final", FINAL_IDS)):
        for family, n, k in CONDITIONS:
            for instance_id in ids:
                instance = generate_instance(family, n, instance_id)
                started = perf_counter()
                value, witness = exact_optimum(instance, k)
                elapsed = perf_counter() - started
                rows.append({"role": role, "family": family, "n": n, "k": k,
                             "instance_id": instance_id, "optimum": value,
                             "witness": str(witness), "solver_seconds": elapsed})
    path = args.output.resolve() / "exact_solver_timings.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"timed {len(rows)} exact solves; total {sum(r['solver_seconds'] for r in rows):.6f} s")


if __name__ == "__main__":
    main()

