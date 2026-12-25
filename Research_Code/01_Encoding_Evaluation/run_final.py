#!/usr/bin/env python3
"""Execute the training, frozen selection, final, and boundary FINAL_V1 runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from collections import defaultdict
from importlib.metadata import version
from math import perm, sqrt
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from encoding_eval.experiments import (
    exact_optimum,
    generate_instance,
    initial_physical_candidate,
    make_relabeling,
    raw_ktsp_length,
    run_cma,
    run_direct,
    run_uniform,
)


ENCODINGS = ("block_cma", "lex_cma", "key_cma")
METHODS = ENCODINGS + ("direct", "uniform")
SIGMAS = (0.0001, 0.001, 0.01, 0.05, 0.25)
TRAIN_IDS = (10, 11)
FINAL_IDS = tuple(range(200, 212))
SEEDS = (0, 1, 2)
LABELS = (0, 1, 2)
CONDITIONS = (
    (("path", 8, 2), ("path", 8, 4), ("path", 8, 8),
     ("path", 12, 3), ("path", 12, 6), ("path", 12, 12),
     ("ktsp", 12, 3), ("ktsp", 12, 6), ("ktsp", 12, 12),
     ("order", 12, 12))
)
BOUNDARY_CONDITIONS = (("path", 12, 6), ("order", 12, 12))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty table {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, separators=(",", ":"), sort_keys=True)
                             if isinstance(value, (tuple, list, dict)) else value
                             for key, value in row.items()})


def result_row(raw: dict, phase: str, family: str, n: int, k: int,
               instance_id: int, seed: int, label_id: int, optimum: float,
               witness: tuple[int, ...], budget: int, boundary: str) -> dict:
    gap = raw["best_value"] - optimum
    if family == "ktsp":
        denominator = (k + 1) * sqrt(2.0)
        optimum_raw = optimum * denominator
        best_raw = raw["best_value"] * denominator
        relative_gap = gap / optimum if optimum else 0.0
    else:
        optimum_raw = best_raw = relative_gap = None
    return {
        "phase": phase, "family": family, "n": n, "k": k,
        "instance_id": instance_id, "seed": seed, "label_id": label_id,
        "method": raw["method"], "boundary_policy": boundary,
        "dimension": raw["dimension"], "sigma0": raw["sigma0"],
        "cma_population": raw["cma_population"], "budget": budget,
        "search_space_size": perm(n, k), "optimum": optimum,
        "optimum_witness": witness, "best_value": raw["best_value"],
        "gap": gap, "relative_gap": relative_gap,
        "ktsp_optimum_raw_length": optimum_raw, "ktsp_best_raw_length": best_raw,
        "success": gap <= 1e-10,
        "initial_physical_tuple": raw["initial_physical_tuple"],
        "final_physical_tuple": raw["final_physical_tuple"],
        "best_physical_tuple": raw["best_physical_tuple"],
        "attempted_draws": raw["attempted_draws"],
        "rejected_draws": raw["rejected_draws"],
        "objective_calls": raw["objective_calls"],
        "unique_tuples": raw["unique_tuples"], "unique_subsets": raw["unique_subsets"],
        "decoder_seconds": raw["decoder_seconds"], "wall_seconds": raw["wall_seconds"],
        "restart_count": raw["restart_count"],
        "termination_details": raw["termination_details"],
        "failure_status": raw["failure_status"],
        "float_initial_changed": raw["float_initial_changed"],
    }


def trace_rows(trace: list[dict], row: dict) -> list[dict]:
    prefix_keys = ("phase", "family", "n", "k", "instance_id", "seed", "label_id",
                   "method", "boundary_policy", "sigma0")
    result = []
    for point in trace:
        item = {key: row[key] for key in prefix_keys}
        item.update(point)
        item["gap"] = point["best_value"] - row["optimum"]
        result.append(item)
    return result


def select_with_tolerance(values: dict, priority: tuple, tolerance: float):
    best = min(values.values())
    eligible = {key for key, value in values.items() if value <= best + tolerance}
    return next(key for key in priority if key in eligible)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()

    # Training instances only: final instances are not generated until choices freeze.
    training_instances = {(family, n, iid): generate_instance(family, n, iid)
                          for family, n, _k in CONDITIONS for iid in TRAIN_IDS}
    training_optima = {}
    training_records = []
    seen_instances = set()
    for family, n, k in CONDITIONS:
        for iid in TRAIN_IDS:
            instance = training_instances[(family, n, iid)]
            optimum, witness = exact_optimum(instance, k)
            training_optima[(family, n, k, iid)] = (optimum, witness)
            key = (family, n, iid)
            if key not in seen_instances:
                record = instance.as_dict()
                record["optima"] = {}
                training_records.append(record)
                seen_instances.add(key)
            next(r for r in training_records
                 if (r["family"], r["n"], r["instance_id"]) == key)["optima"][str(k)] = {
                     "value": optimum, "witness": witness}
    (output / "training_instances_and_optima.json").write_text(
        json.dumps(training_records, indent=2), encoding="utf-8")

    training_runs, training_traces = [], []
    gap_groups: dict[tuple, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    completed = 0
    for family, n, k in CONDITIONS:
        for method in ENCODINGS:
            for sigma in SIGMAS:
                for iid in TRAIN_IDS:
                    instance = training_instances[(family, n, iid)]
                    optimum, witness = training_optima[(family, n, k, iid)]
                    relabeling = make_relabeling(family, n, iid, 0)
                    for seed in (0, 1):
                        initial = initial_physical_candidate(family, n, k, iid, seed)
                        raw, trace = run_cma(method, instance, k, relabeling, initial,
                                             sigma, 1000, seed, 0,
                                             (1, 100, 250, 500, 1000))
                        row = result_row(raw, "training", family, n, k, iid, seed, 0,
                                         optimum, witness, 1000, "rejection")
                        training_runs.append(row)
                        training_traces.extend(trace_rows(trace, row))
                        gap_groups[(family, n, k, method)][sigma].append(abs(row["gap"]))
                        completed += 1
                        if completed % 100 == 0:
                            print(f"training {completed}/600", flush=True)
    write_csv(output / "training_runs.csv", training_runs)
    write_csv(output / "training_traces.csv", training_traces)

    frozen_conditions = []
    selected_sigmas = {}
    selected_encodings = {}
    for family, n, k in CONDITIONS:
        encoding_means = {}
        encoding_records = {}
        for method in ENCODINGS:
            sigma_means = {sigma: mean(gap_groups[(family, n, k, method)][sigma])
                           for sigma in SIGMAS}
            chosen_sigma = select_with_tolerance(sigma_means, tuple(reversed(SIGMAS)), 1e-12)
            selected_sigmas[(family, n, k, method)] = chosen_sigma
            encoding_means[method] = sigma_means[chosen_sigma]
            encoding_records[method] = {
                "mean_absolute_gap_by_sigma": {str(s): sigma_means[s] for s in SIGMAS},
                "selected_sigma": chosen_sigma,
                "selected_sigma_mean_absolute_gap": sigma_means[chosen_sigma],
            }
        selected = select_with_tolerance(
            encoding_means, ("key_cma", "lex_cma", "block_cma"), 1e-12)
        selected_encodings[(family, n, k)] = selected
        frozen_conditions.append({"family": family, "n": n, "k": k,
                                  "encodings": encoding_records,
                                  "selected_encoding": selected,
                                  "encoding_tie_priority": ["key_cma", "lex_cma", "block_cma"]})
    frozen = {
        "protocol": "FINAL_V1.md",
        "protocol_sha256": "00f523145450994ecc2fa1816a86183a748f2c70677a7292deb6b5ab115f63da",
        "training_instance_ids": list(TRAIN_IDS), "training_seeds": [0, 1],
        "selection_metric": "mean absolute normalized gap",
        "sigma_tie_rule": "within 1e-12 choose largest",
        "encoding_tie_rule": "within 1e-12 prefer keys, then lex, then block",
        "conditions": frozen_conditions,
    }
    frozen_bytes = (json.dumps(frozen, indent=2, sort_keys=True) + "\n").encode()
    frozen_path = output / "FROZEN_TRAINING_DECISIONS.json"
    frozen_path.write_bytes(frozen_bytes)
    frozen_hash = hashlib.sha256(frozen_bytes).hexdigest()
    (output / "FROZEN_TRAINING_DECISIONS.sha256").write_text(
        f"{frozen_hash}  {frozen_path.name}\n", encoding="utf-8")
    print(f"FROZEN {frozen_hash}", flush=True)

    # Only now generate and evaluate held-out instances.
    final_instances = {(family, n, iid): generate_instance(family, n, iid)
                       for family, n, _k in CONDITIONS for iid in FINAL_IDS}
    final_optima, final_records = {}, []
    seen_instances.clear()
    for family, n, k in CONDITIONS:
        for iid in FINAL_IDS:
            instance = final_instances[(family, n, iid)]
            optimum, witness = exact_optimum(instance, k)
            final_optima[(family, n, k, iid)] = (optimum, witness)
            key = (family, n, iid)
            if key not in seen_instances:
                record = instance.as_dict()
                record["optima"] = {}
                record["relabelings_new_to_old"] = {
                    str(label): make_relabeling(family, n, iid, label).new_to_old
                    for label in LABELS}
                final_records.append(record)
                seen_instances.add(key)
            next(r for r in final_records
                 if (r["family"], r["n"], r["instance_id"]) == key)["optima"][str(k)] = {
                     "value": optimum, "witness": witness,
                     "ktsp_raw_length": raw_ktsp_length(instance, witness)
                     if family == "ktsp" else None}
    (output / "final_instances_and_optima.json").write_text(
        json.dumps(final_records, indent=2), encoding="utf-8")

    final_runs, final_traces = [], []
    completed = 0
    for family, n, k in CONDITIONS:
        for iid in FINAL_IDS:
            instance = final_instances[(family, n, iid)]
            optimum, witness = final_optima[(family, n, k, iid)]
            for seed in SEEDS:
                initial = initial_physical_candidate(family, n, k, iid, seed)
                for label in LABELS:
                    relabeling = make_relabeling(family, n, iid, label)
                    for method in METHODS:
                        if method in ENCODINGS:
                            raw, trace = run_cma(
                                method, instance, k, relabeling, initial,
                                selected_sigmas[(family, n, k, method)], 2000,
                                seed, label, (1, 100, 250, 500, 1000, 2000))
                            boundary = "rejection"
                        elif method == "direct":
                            raw, trace = run_direct(instance, k, relabeling, initial,
                                                    2000, seed, label,
                                                    (1, 100, 250, 500, 1000, 2000))
                            boundary = "not_applicable"
                        else:
                            raw, trace = run_uniform(instance, k, relabeling, initial,
                                                     2000, seed, label,
                                                     (1, 100, 250, 500, 1000, 2000))
                            boundary = "not_applicable"
                        row = result_row(raw, "final", family, n, k, iid, seed, label,
                                         optimum, witness, 2000, boundary)
                        final_runs.append(row)
                        final_traces.extend(trace_rows(trace, row))
                        completed += 1
                        if completed % 200 == 0:
                            print(f"final {completed}/5400", flush=True)
    write_csv(output / "final_runs.csv", final_runs)
    write_csv(output / "final_traces.csv", final_traces)

    boundary_runs, boundary_traces = [], []
    completed = 0
    for family, n, k in BOUNDARY_CONDITIONS:
        for iid in FINAL_IDS:
            instance = final_instances[(family, n, iid)]
            optimum, witness = final_optima[(family, n, k, iid)]
            for seed in SEEDS:
                initial = initial_physical_candidate(family, n, k, iid, seed)
                for label in LABELS:
                    relabeling = make_relabeling(family, n, iid, label)
                    for method in ENCODINGS:
                        raw, trace = run_cma(
                            method, instance, k, relabeling, initial,
                            selected_sigmas[(family, n, k, method)], 2000,
                            seed, label, (1, 100, 250, 500, 1000, 2000),
                            boundary_policy="reflection")
                        row = result_row(raw, "boundary", family, n, k, iid, seed,
                                         label, optimum, witness, 2000, "reflection")
                        boundary_runs.append(row)
                        boundary_traces.extend(trace_rows(trace, row))
                        completed += 1
                        if completed % 100 == 0:
                            print(f"boundary {completed}/648", flush=True)
    write_csv(output / "boundary_runs.csv", boundary_runs)
    write_csv(output / "boundary_traces.csv", boundary_traces)

    environment = {
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "cma": version("cma"),
        "pandas": version("pandas"), "protocol": "FINAL_V1.md",
        "protocol_sha256": frozen["protocol_sha256"],
        "frozen_decision_sha256": frozen_hash,
        "training_run_count": len(training_runs), "final_run_count": len(final_runs),
        "boundary_run_count": len(boundary_runs),
        "elapsed_seconds": perf_counter() - started,
        "command": "PYTHONPATH=vendor:src <bundled-python> run_final.py --output <article-output>",
    }
    (output / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    print(json.dumps(environment, indent=2), flush=True)


if __name__ == "__main__":
    main()
