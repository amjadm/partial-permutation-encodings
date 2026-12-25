#!/usr/bin/env python3
"""Execute archived Article 01 PILOT_V1 and retain complete machine-readable results."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from collections import defaultdict
from importlib.metadata import version
from math import perm
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from encoding_eval.experiments import (
    FAMILY_ID,
    exact_optimum,
    generate_instance,
    initial_physical_candidate,
    make_relabeling,
    run_cma,
    run_direct,
    run_uniform,
)


FAMILIES = ("subset", "order", "path")
NS = (8, 12)
METHODS = ("block_cma", "lex_cma", "key_cma", "direct", "uniform")
CMAS = METHODS[:3]
SIGMAS = (0.05, 0.25)
TUNING_INSTANCES = (0, 1)
PILOT_INSTANCES = (100, 101, 102)
SEEDS = (0, 1, 2)
LABELS = (0, 1, 2)


def ks(n: int) -> tuple[int, ...]:
    return (n // 4, n // 2, n)


def csv_value(value):
    if isinstance(value, (tuple, list, dict)):
        return json.dumps(value, separators=(",", ":"), sort_keys=True)
    return value


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(value) for key, value in row.items()})


def enrich(result: dict, *, phase: str, family: str, n: int, k: int,
           instance_id: int, seed: int, label_id: int, optimum: float,
           optimum_witness: tuple[int, ...], budget: int) -> dict:
    result = dict(result)
    result.update({
        "phase": phase, "family": family, "n": n, "k": k,
        "instance_id": instance_id, "seed": seed, "label_id": label_id,
        "budget": budget, "search_space_size": perm(n, k),
        "optimum": optimum, "optimum_witness": optimum_witness,
        "gap": result["best_value"] - optimum,
        "success": result["best_value"] - optimum <= 1e-10,
    })
    ordered = ("phase", "family", "n", "k", "instance_id", "seed", "label_id",
               "method", "dimension", "sigma0", "cma_population", "budget",
               "search_space_size", "optimum", "optimum_witness", "best_value",
               "gap", "success", "initial_physical_tuple", "final_physical_tuple",
               "best_physical_tuple", "attempted_draws", "rejected_draws",
               "objective_calls", "unique_tuples", "unique_subsets",
               "decoder_seconds", "wall_seconds", "restart_count",
               "termination_details", "failure_status", "float_initial_changed")
    return {key: result[key] for key in ordered}


def enrich_traces(trace: list[dict], run: dict) -> list[dict]:
    keys = ("phase", "family", "n", "k", "instance_id", "seed", "label_id", "method")
    prefix = {key: run[key] for key in keys}
    rows = []
    for point in trace:
        row = dict(prefix)
        row.update(point)
        row["gap"] = point["best_value"] - run["optimum"]
        rows.append(row)
    return rows


def cma_smoke() -> dict:
    import cma
    es = cma.CMAEvolutionStrategy([0.5], 0.25,
                                  {"seed": 123, "popsize": 8, "verbose": -9,
                                   "verb_disp": 0, "verb_log": 0})
    rejected = 0
    for _ in range(10):
        xs = []
        while len(xs) < 8:
            x = es.ask(1)[0]
            if 0.0 <= x[0] <= 1.0:
                xs.append(x)
            else:
                rejected += 1
        es.tell(xs, [(x[0] - 0.37) ** 2 for x in xs])
    return {"library": "cma", "version": cma.__version__, "dimension": es.N,
            "accepted_evaluations": es.countevals, "rejected_draws": rejected,
            "best_value": es.result.fbest, "stop": dict(es.stop()), "passed": es.N == 1}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()

    smoke = cma_smoke()
    if not smoke["passed"]:
        raise RuntimeError("pycma did not run in true dimension 1")
    (output / "cma_1d_smoke.json").write_text(json.dumps(smoke, indent=2), encoding="utf-8")

    all_instance_ids = TUNING_INSTANCES + PILOT_INSTANCES
    instances = {(family, n, instance_id): generate_instance(family, n, instance_id)
                 for family in FAMILIES for n in NS for instance_id in all_instance_ids}
    optima = {}
    instance_records = []
    for key, instance in instances.items():
        record = instance.as_dict()
        record["optima"] = {}
        for k in ks(instance.n):
            optimum, witness = exact_optimum(instance, k)
            optima[key + (k,)] = (optimum, witness)
            record["optima"][str(k)] = {"value": optimum, "witness": witness}
        labels = (0,) if instance.instance_id in TUNING_INSTANCES else LABELS
        record["relabelings_new_to_old"] = {
            str(label): make_relabeling(instance.family, instance.n,
                                        instance.instance_id, label).new_to_old
            for label in labels
        }
        instance_records.append(record)
    (output / "instances_and_optima.json").write_text(
        json.dumps(instance_records, indent=2), encoding="utf-8")

    tuning_runs: list[dict] = []
    tuning_traces: list[dict] = []
    tuning_groups: dict[tuple, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    count = 0
    for family in FAMILIES:
        for n in NS:
            for k in ks(n):
                for method in CMAS:
                    for sigma in SIGMAS:
                        for instance_id in TUNING_INSTANCES:
                            instance = instances[(family, n, instance_id)]
                            optimum, witness = optima[(family, n, instance_id, k)]
                            relabeling = make_relabeling(family, n, instance_id, 0)
                            for seed in (0, 1):
                                initial = initial_physical_candidate(family, n, k,
                                                                     instance_id, seed)
                                raw, trace = run_cma(method, instance, k, relabeling,
                                                     initial, sigma, 512, seed, 0,
                                                     (1, 100, 250, 500, 512))
                                row = enrich(raw, phase="tuning", family=family, n=n, k=k,
                                             instance_id=instance_id, seed=seed, label_id=0,
                                             optimum=optimum, optimum_witness=witness, budget=512)
                                tuning_runs.append(row)
                                tuning_traces.extend(enrich_traces(trace, row))
                                tuning_groups[(method, family, n, k)][sigma].append(row["gap"])
                                count += 1
                                if count % 100 == 0:
                                    print(f"tuning {count}/432", flush=True)

    selected = []
    selected_map = {}
    for condition in sorted(tuning_groups):
        means = {sigma: mean(tuning_groups[condition][sigma]) for sigma in SIGMAS}
        chosen = 0.05 if means[0.05] < means[0.25] else 0.25
        selected_map[condition] = chosen
        method, family, n, k = condition
        selected.append({"method": method, "family": family, "n": n, "k": k,
                         "mean_gap_sigma_0.05": means[0.05],
                         "mean_gap_sigma_0.25": means[0.25],
                         "selected_sigma": chosen, "tie_rule": "0.25"})
    write_csv(output / "tuning_runs.csv", tuning_runs)
    write_csv(output / "tuning_traces.csv", tuning_traces)
    write_csv(output / "selected_sigmas.csv", selected)

    pilot_runs: list[dict] = []
    pilot_traces: list[dict] = []
    count = 0
    for family in FAMILIES:
        for n in NS:
            for k in ks(n):
                for instance_id in PILOT_INSTANCES:
                    instance = instances[(family, n, instance_id)]
                    optimum, witness = optima[(family, n, instance_id, k)]
                    for seed in SEEDS:
                        initial = initial_physical_candidate(family, n, k, instance_id, seed)
                        for label_id in LABELS:
                            relabeling = make_relabeling(family, n, instance_id, label_id)
                            for method in METHODS:
                                if method in CMAS:
                                    sigma = selected_map[(method, family, n, k)]
                                    raw, trace = run_cma(method, instance, k, relabeling,
                                                         initial, sigma, 1000, seed, label_id,
                                                         (1, 100, 250, 500, 1000))
                                elif method == "direct":
                                    raw, trace = run_direct(instance, k, relabeling, initial,
                                                            1000, seed, label_id,
                                                            (1, 100, 250, 500, 1000))
                                else:
                                    raw, trace = run_uniform(instance, k, relabeling, initial,
                                                             1000, seed, label_id,
                                                             (1, 100, 250, 500, 1000))
                                row = enrich(raw, phase="pilot", family=family, n=n, k=k,
                                             instance_id=instance_id, seed=seed,
                                             label_id=label_id, optimum=optimum,
                                             optimum_witness=witness, budget=1000)
                                pilot_runs.append(row)
                                pilot_traces.extend(enrich_traces(trace, row))
                                count += 1
                                if count % 100 == 0:
                                    print(f"pilot {count}/2430", flush=True)
    write_csv(output / "pilot_runs.csv", pilot_runs)
    write_csv(output / "pilot_traces.csv", pilot_traces)

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "cma": version("cma"),
        "protocol": "PILOT_V1.md",
        "tuning_run_count": len(tuning_runs),
        "pilot_run_count": len(pilot_runs),
        "elapsed_seconds": perf_counter() - started,
        "command": "PYTHONPATH=vendor:src <bundled-python> run_pilot.py --output <article-output>",
    }
    (output / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    print(json.dumps(environment, indent=2), flush=True)


if __name__ == "__main__":
    main()
