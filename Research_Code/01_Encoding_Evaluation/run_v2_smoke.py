#!/usr/bin/env python3
"""Run pre-freeze v2 correctness/runtime smoke cases; never held-out evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from encoding_eval import ObjectRelabeling
from encoding_eval.experiments import BASE_NAMESPACE
from encoding_eval.v2_benchmarks import generate_v2_path, load_tsplib
from encoding_eval.v2_optimizers import run_brkga, run_cma_v2, run_de, run_ils, run_pso


METHODS = tuple(f"{encoding}_{algorithm}"
                for algorithm in ("cma", "de", "pso")
                for encoding in ("block", "lex", "key")) + ("brkga", "ils")


def initial_candidate(family_code: int, n: int, k: int,
                      instance_id: int, seed: int) -> tuple[int, ...]:
    rng = np.random.default_rng(np.random.SeedSequence(
        [BASE_NAMESPACE, 210, family_code, n, k, instance_id, seed]))
    return tuple(int(x) for x in rng.choice(n, size=k, replace=False))


def encode_cell(value):
    if isinstance(value, (tuple, list, dict)) or value is None:
        return json.dumps(value, separators=(",", ":"), sort_keys=True)
    return value


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: encode_cell(value) for key, value in row.items()}
                         for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tsplib", required=True, type=Path)
    parser.add_argument("--budget", type=int, default=1000)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("refusing to overwrite a nonempty smoke directory")
    args.output.mkdir(parents=True, exist_ok=True)
    trace_points = tuple(sorted({1, 100, 500, args.budget}))
    conditions = []
    for n in (20, 50, 100):
        conditions.append(("path", f"path{n}", generate_v2_path(n, 9900 + n), n // 2))
    for iid, name in enumerate(("eil51", "rd100", "ch150")):
        instance = load_tsplib(args.tsplib / f"{name}.tsp", 100 + iid)
        conditions.append(("tsplib", name, instance, (instance.n + 1) // 2))

    started_all = perf_counter()
    rows, traces = [], []
    for family, condition, instance, k in conditions:
        initial = initial_candidate(1 if family == "path" else 2,
                                    instance.n, k, instance.instance_id, 900)
        relabeling = ObjectRelabeling(tuple(range(instance.n)))
        for method in METHODS:
            started = perf_counter()
            if method.endswith("_cma"):
                encoding = method.split("_", 1)[0]
                result, trace = run_cma_v2(
                    encoding, instance, k, relabeling, initial, args.budget,
                    900, 0, trace_points, sigma0=0.05, population_size=40)
            elif method.endswith("_de"):
                encoding = method.split("_", 1)[0]
                result, trace = run_de(
                    encoding, instance, k, relabeling, initial, args.budget,
                    900, 0, trace_points, population_size=40)
            elif method.endswith("_pso"):
                encoding = method.split("_", 1)[0]
                result, trace = run_pso(
                    encoding, instance, k, relabeling, initial, args.budget,
                    900, 0, trace_points, swarm_size=40)
            elif method == "brkga":
                result, trace = run_brkga(
                    instance, k, relabeling, initial, args.budget, 900, 0,
                    trace_points, population_size=100)
            else:
                result, trace = run_ils(
                    instance, k, relabeling, initial, args.budget, 900, 0,
                    trace_points)
            result.update({"smoke_family": family, "condition": condition,
                           "n": instance.n, "k": k, "smoke_seed": 900,
                           "measured_runner_seconds": perf_counter() - started})
            rows.append(result)
            for item in trace:
                traces.append({"condition": condition, "n": instance.n, "k": k,
                               "method": result["method"], **item})
            print(condition, method, f"{result['wall_seconds']:.4f}s",
                  f"valid={result['valid_objective_calls']}",
                  f"invalid={result['invalid_decoder_proposals']}", flush=True)
    write_csv(args.output / "smoke_runs.csv", rows)
    write_csv(args.output / "smoke_traces.csv", traces)
    metadata = {
        "status": "pre-freeze runtime/correctness smoke; not held-out evaluation",
        "budget_per_run": args.budget, "run_count": len(rows),
        "methods": METHODS, "conditions": [name for _f, name, _i, _k in conditions],
        "elapsed_seconds": perf_counter() - started_all,
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "cma": version("cma"),
        "rng_namespace": [hex(BASE_NAMESPACE), 210],
    }
    (args.output / "smoke_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
