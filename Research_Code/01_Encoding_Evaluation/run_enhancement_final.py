#!/usr/bin/env python3
"""Run the held-out union grid for the frozen rank-order follow-up study."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import shutil
import sys
import traceback
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np

from encoding_eval.experiments import exact_optimum
from enhancement.rank_order_study import (
    CANDIDATES, ENCODINGS, EVAL_IDS, EVAL_SEEDS, FIXED_INDEX, K, N, OPTIMIZERS,
    generate_path_instance, initial_candidate, load_scramble, run_continuous, run_ils,
)
from enhancement.study_io import (load_run_bundles, materialize_jsonl, sha256,
                                  verify_manifest, write_json, write_run_bundle)


_INSTANCES = {}
_SCRAMBLES = {}


def _init_worker(instances, map_paths):
    global _INSTANCES, _SCRAMBLES
    _INSTANCES = instances
    _SCRAMBLES = {index: load_scramble(Path(path)) for index, path in map_paths.items()}


def _run(task):
    instance = _INSTANCES[task["index"]]
    initial = initial_candidate(1, task["index"], task["seed"])
    try:
        if task["optimizer"] == "ils":
            result, trace = run_ils(instance, initial, 5000, task["seed"], 1,
                                    task["index"])
        else:
            result, trace = run_continuous(
                task["optimizer"], task["encoding"], task["configuration"],
                instance, initial, 5000, task["seed"], 1, task["index"],
                _SCRAMBLES[task["index"]])
        row = {**task, "n": N, "k": K, **result}
        for item in trace:
            item.update({key: task[key] for key in (
                "run_id", "stage", "instance_id", "index", "seed", "optimizer",
                "encoding", "configuration", "method", "fixed_role", "tuned_role")})
        return row, trace
    except Exception as error:
        return ({**task, "n": N, "k": K, "failure_status": type(error).__name__,
                 "failure_message": str(error), "failure_traceback": traceback.format_exc()}, [])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--code-manifest", required=True, type=Path)
    parser.add_argument("--training-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    nonempty = args.output.exists() and any(args.output.iterdir())
    if nonempty and not args.resume:
        raise SystemExit("refusing to overwrite a nonempty final directory")
    args.output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output).free < 1024**3:
        raise SystemExit("launch requires at least 1 GiB free space")
    protocol_hash = sha256(args.protocol)
    if protocol_hash != "4c82af4f76032f1de2a3df8f321128534cdf2ed06d3003c65a61821f0fe3ef1e":
        raise SystemExit("unexpected frozen protocol hash")
    code_hash = verify_manifest(args.code_manifest, Path(__file__).resolve().parent)
    choice_path = args.training_dir / "FROZEN_ENHANCEMENT_CHOICES.json"
    choices_hash = sha256(choice_path)
    choices = json.loads(choice_path.read_text())
    if choices["protocol_sha256"] != protocol_hash or \
            choices["execution_code_manifest_sha256"] != code_hash:
        raise SystemExit("frozen choices do not match protocol/execution source")
    map_dir = args.training_dir / "scramble_maps"
    map_hash = verify_manifest(map_dir / "MANIFEST.sha256", map_dir)
    if map_hash != choices["scramble_manifest_sha256"]:
        raise SystemExit("scramble manifest differs from training freeze")

    # Held-out objectives are generated only after choices and every scramble
    # array have been frozen and verified.
    instances = {index: generate_path_instance(1, index, instance_id)
                 for index, instance_id in enumerate(EVAL_IDS)}
    instance_records = []
    for index, instance in instances.items():
        optimum, witness = exact_optimum(instance, K)
        if abs(instance.objective(witness) - optimum) > 1e-12:
            raise AssertionError("exact witness failed")
        instance_records.append({
            "stage": 1, "index": index, "instance_id": instance.instance_id,
            "rng_entropy": [20260926, 1102, 1, index],
            "node_values": instance.node_values, "edge_values": instance.edge_values,
            "exact_optimum": optimum, "exact_witness": witness,
        })
    if nonempty:
        if json.loads((args.output / "evaluation_instances.json").read_text()) != instance_records:
            raise SystemExit("resumed evaluation instances differ")
    else:
        write_json(args.output / "evaluation_instances.json", instance_records)
    map_paths = {index: str(map_dir / f"scramble_stage1_index{index}_{instance_id}.npy")
                 for index, instance_id in enumerate(EVAL_IDS)}

    tasks = []
    role_records = []
    for index, instance_id in enumerate(EVAL_IDS):
        for seed in EVAL_SEEDS:
            for optimizer in OPTIMIZERS:
                for encoding in ENCODINGS:
                    method = f"{encoding}_{optimizer}"
                    selected = int(choices["selected"][method]["configuration"])
                    fixed = FIXED_INDEX[optimizer]
                    for configuration in sorted({fixed, selected}):
                        fixed_role = configuration == fixed
                        tuned_role = configuration == selected
                        run_id = f"eval-{index}-{seed}-{method}-c{configuration}"
                        tasks.append({
                            "run_id": run_id, "stage": "evaluation", "index": index,
                            "instance_id": instance_id, "seed": seed,
                            "optimizer": optimizer, "encoding": encoding,
                            "configuration": configuration, "method": method,
                            "parameter_value": CANDIDATES[optimizer][configuration],
                            "fixed_role": fixed_role, "tuned_role": tuned_role,
                            "budget": 5000,
                        })
                        role_records.append({"run_id": run_id, "fixed_role": fixed_role,
                                             "tuned_role": tuned_role})
            tasks.append({
                "run_id": f"eval-{index}-{seed}-ils-c0", "stage": "evaluation",
                "index": index, "instance_id": instance_id, "seed": seed,
                "optimizer": "ils", "encoding": "direct", "configuration": 0,
                "method": "ils", "parameter_value": None,
                "fixed_role": False, "tuned_role": False, "budget": 5000,
            })
    if len(tasks) > 3000 or len({task["run_id"] for task in tasks}) != len(tasks):
        raise AssertionError("final union grid invalid")
    if nonempty:
        if json.loads((args.output / "planned_union_grid.json").read_text()) != tasks:
            raise SystemExit("resumed planned union grid differs")
    else:
        write_json(args.output / "planned_union_grid.json", tasks)

    started = perf_counter(); failures = 0
    run_path = args.output / "final_runs.jsonl"
    trace_path = args.output / "final_traces.jsonl"
    bundle_dir = args.output / "committed_runs"
    completed_ids = set(load_run_bundles(bundle_dir, (1, 100, 500, 1000, 2000, 5000)))
    remaining = [task for task in tasks if task["run_id"] not in completed_ids]
    context = mp.get_context("spawn")
    with context.Pool(args.workers, initializer=_init_worker,
                      initargs=(instances, map_paths)) as pool:
        for completed, (row, trace) in enumerate(pool.imap(_run, remaining, chunksize=2), 1):
            if row.get("failure_status"):
                failed = args.output / "failed_runs"
                write_run_bundle(failed, row["run_id"], row, trace)
                pool.terminate()
                raise SystemExit(f"evaluation stopped on failed run {row['run_id']}")
            write_run_bundle(bundle_dir, row["run_id"], row, trace)
            if completed % 100 == 0:
                if shutil.disk_usage(args.output).free < 256 * 1024**2:
                    pool.terminate()
                    raise SystemExit("runtime free-space guard stopped evaluation below 256 MiB")
                print(f"evaluation {len(completed_ids)+completed}/{len(tasks)} failures={failures}",
                      flush=True)
    materialize_jsonl(bundle_dir, tasks, run_path, trace_path,
                      (1, 100, 500, 1000, 2000, 5000))
    records = [json.loads(line) for line in run_path.read_text().splitlines()]
    if len(records) != len(tasks) or len({row["run_id"] for row in records}) != len(tasks):
        raise SystemExit("final union grid incomplete after execution")
    environment = {
        "protocol_sha256": protocol_hash, "execution_code_manifest_sha256": code_hash,
        "choices_sha256": choices_hash, "scramble_manifest_sha256": map_hash,
        "run_count": len(tasks), "proposal_count": len(tasks) * 5000,
        "workers": args.workers, "elapsed_seconds": perf_counter() - started,
        "failures": failures, "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "cma": version("cma"),
        "thread_environment": {name: os.environ.get(name) for name in
                               ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                "NUMEXPR_NUM_THREADS")},
    }
    write_json(args.output / "environment.json", environment)
    print(json.dumps(environment, indent=2))
    if failures:
        raise SystemExit(f"evaluation produced {failures} failures")


if __name__ == "__main__":
    main()
