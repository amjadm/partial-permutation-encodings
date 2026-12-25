#!/usr/bin/env python3
"""Audit and analyze the frozen rank-order enhancement study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from encoding_eval.experiments import Instance
from enhancement.study_io import verify_manifest


CHECKPOINTS = (1, 100, 500, 1000, 2000, 5000)
BOOTSTRAP_SEED = 2026092601
TOLERANCE = 1e-12


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap_ci(values, seed: int, resamples: int = 10_000):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("bootstrap values must be a nonempty finite vector")
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(resamples, len(values)), replace=True).mean(axis=1)
    return tuple(float(value) for value in np.quantile(samples, (0.025, 0.975)))


def exact_signflip(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not 1 <= len(values) <= 20 or not np.isfinite(values).all():
        raise ValueError("sign-flip values must be a finite vector of length 1..20")
    observed = abs(float(values.mean()))
    extreme = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        statistic = abs(float(np.mean(values * np.asarray(signs))))
        extreme += statistic >= observed - 1e-15
    return extreme, 2 ** len(values), extreme / (2 ** len(values))


def holm_adjust(pvalues):
    if not pvalues or any(not 0 <= value <= 1 for value in pvalues):
        raise ValueError("p-values must be a nonempty list in [0,1]")
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError(f"cannot write empty table {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def grouped_mean(rows, keys, value):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(float(row[value]))
    return {key: float(np.mean(values)) for key, values in groups.items()}


def candidate_feasible(candidate, n=12, k=6):
    return (len(candidate) == k and len(set(candidate)) == k and
            all(isinstance(value, int) and 0 <= value < n for value in candidate))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-dir", required=True, type=Path)
    parser.add_argument("--final-dir", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--execution-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("refusing to overwrite a nonempty analysis directory")
    args.output.mkdir(parents=True, exist_ok=True)

    training = read_jsonl(args.training_dir / "training_runs.jsonl")
    training_traces = read_jsonl(args.training_dir / "training_traces.jsonl")
    runs = read_jsonl(args.final_dir / "final_runs.jsonl")
    traces = read_jsonl(args.final_dir / "final_traces.jsonl")
    planned = json.loads((args.final_dir / "planned_union_grid.json").read_text())
    choices = json.loads((args.training_dir / "FROZEN_ENHANCEMENT_CHOICES.json").read_text())
    train_env = json.loads((args.training_dir / "environment.json").read_text())
    final_env = json.loads((args.final_dir / "environment.json").read_text())
    instance_records = json.loads((args.final_dir / "evaluation_instances.json").read_text())
    training_instance_records = json.loads(
        (args.training_dir / "training_instances.json").read_text())
    instances = {
        record["index"]: Instance("path", 12, record["instance_id"],
                                  tuple(record["node_values"]),
                                  edge_values=tuple(tuple(x) for x in record["edge_values"]))
        for record in instance_records
    }
    training_instances = {
        record["index"]: Instance("path", 12, record["instance_id"],
                                  tuple(record["node_values"]),
                                  edge_values=tuple(tuple(x) for x in record["edge_values"]))
        for record in training_instance_records
    }

    run_by_id = {row["run_id"]: row for row in runs}
    trace_by_run = defaultdict(list)
    for row in traces:
        trace_by_run[row["run_id"]].append(row)
    planned_ids = [row["run_id"] for row in planned]
    feasibility = training_feasibility = True
    run_errors, trace_errors, witness_errors = [], [], []
    training_run_errors, training_trace_errors = [], []
    for row in training:
        instance = training_instances[row["index"]]
        for field in ("initial_physical_tuple", "initial_decoded_physical_tuple",
                      "final_physical_tuple", "best_physical_tuple"):
            training_feasibility &= candidate_feasible(row[field])
        training_run_errors.append(abs(instance.objective(tuple(row["best_physical_tuple"])) -
                                       row["best_value"]))
    for row in training_traces:
        training_feasibility &= candidate_feasible(row["best_physical_tuple"])
        training_trace_errors.append(abs(training_instances[row["index"]].objective(
            tuple(row["best_physical_tuple"])) - row["best_value"]))
    for row in runs:
        instance = instances[row["index"]]
        for field in ("initial_physical_tuple", "initial_decoded_physical_tuple",
                      "final_physical_tuple", "best_physical_tuple"):
            feasibility &= candidate_feasible(row[field])
        run_errors.append(abs(instance.objective(tuple(row["best_physical_tuple"])) -
                              row["best_value"]))
    for row in traces:
        feasibility &= candidate_feasible(row["best_physical_tuple"])
        trace_errors.append(abs(instances[row["index"]].objective(
            tuple(row["best_physical_tuple"])) - row["best_value"]))
    for record in instance_records:
        witness_errors.append(abs(instances[record["index"]].objective(
            tuple(record["exact_witness"])) - record["exact_optimum"]))

    monotone_best = monotone_counters = True
    for run_id, group in trace_by_run.items():
        group.sort(key=lambda row: row["proposals"])
        monotone_best &= all(b["best_value"] <= a["best_value"] + 1e-14
                             for a, b in zip(group, group[1:]))
        for field in ("valid_objective_calls", "invalid_decoder_proposals",
                      "unique_tuples", "unique_subsets", "duplicate_tuple_proposals",
                      "duplicate_subset_proposals", "boundary_repaired_proposals",
                      "decoder_seconds", "objective_seconds", "elapsed_seconds"):
            monotone_counters &= all(b[field] >= a[field] - 1e-15
                                     for a, b in zip(group, group[1:]))

    coupled = True
    for index in range(12):
        for seed in range(10):
            values = {tuple(row["initial_physical_tuple"]) for row in runs
                      if row["index"] == index and row["seed"] == seed}
            coupled &= len(values) == 1

    # Independently recompute the protocol's equal-instance-weight training choice.
    recomputed_choices = {}
    for optimizer in ("cma", "de", "pso"):
        for encoding in ("block", "lex", "key", "scramble"):
            method = f"{encoding}_{optimizer}"
            scores = []
            for configuration in range(5):
                source_means = []
                for index in range(6):
                    cell = [row["best_value"] for row in training
                            if row["method"] == method and row["configuration"] == configuration
                            and row["index"] == index]
                    if len(cell) != 3:
                        raise SystemExit("training cell does not contain exactly three seeds")
                    source_means.append(float(np.mean(cell)))
                scores.append(float(np.mean(source_means)))
            minimum = min(scores)
            selected = min(i for i, score in enumerate(scores) if score <= minimum + 1e-12)
            recomputed_choices[method] = (selected, scores[selected])
    choices_recomputed = all(
        recomputed_choices[method][0] == item["configuration"] and
        abs(recomputed_choices[method][1] - item["mean_final_objective"]) <= 1e-15
        for method, item in choices["selected"].items())

    fixed_index = {"cma": 3, "de": 3, "pso": 1}
    role_cells_exact = role_configs_exact = True
    for arm in ("fixed", "tuned"):
        role = f"{arm}_role"
        for optimizer in ("cma", "de", "pso"):
            for encoding in ("block", "lex", "key", "scramble"):
                method = f"{encoding}_{optimizer}"
                expected_config = (fixed_index[optimizer] if arm == "fixed" else
                                   choices["selected"][method]["configuration"])
                subset = [row for row in runs if row[role] and row["method"] == method]
                role_cells_exact &= len(subset) == 120 and all(
                    sum(row["index"] == index for row in subset) == 10 for index in range(12))
                role_configs_exact &= all(row["configuration"] == expected_config for row in subset)

    map_dir = args.training_dir / "scramble_maps"
    actual_map_manifest_hash = verify_manifest(map_dir / "MANIFEST.sha256", map_dir)
    map_records = json.loads((args.training_dir / "scramble_maps.json").read_text())
    map_record_hashes_match = len(map_records) == 18 and all(
        sha256(map_dir / record["path"]) == record["sha256"] for record in map_records)

    checks = {
        "training_rows_1080": len(training) == 1080,
        "training_trace_rows_6480": len(training_traces) == 6480,
        "training_unique_run_ids": len({row["run_id"] for row in training}) == 1080,
        "training_proposals_5400000": sum(row["proposals"] for row in training) == 5_400_000,
        "training_no_failures": not any(row.get("failure_status") for row in training),
        "training_all_valid": sum(row["invalid_decoder_proposals"] for row in training) == 0,
        "training_valid_calls_equal_proposals_and_budget": all(
            row["valid_objective_calls"] == row["proposals"] == row["budget"] == 5000
            for row in training),
        "training_retained_tuples_feasible": bool(training_feasibility),
        "training_run_incumbents_reevaluated": max(training_run_errors) <= 1e-12,
        "training_checkpoint_incumbents_reevaluated": max(training_trace_errors) <= 1e-12,
        "training_choices_independently_recomputed": choices_recomputed,
        "final_rows_match_planned": len(runs) == len(planned) == 2880,
        "final_unique_run_ids": len(run_by_id) == len(runs),
        "final_grid_exact": set(run_by_id) == set(planned_ids) and len(planned_ids) == len(set(planned_ids)),
        "final_trace_rows": len(traces) == len(runs) * len(CHECKPOINTS),
        "final_complete_checkpoints": len(trace_by_run) == len(runs) and all(
            tuple(row["proposals"] for row in sorted(group, key=lambda x: x["proposals"])) == CHECKPOINTS
            for group in trace_by_run.values()),
        "final_proposals_14400000": sum(row["proposals"] for row in runs) == 14_400_000,
        "final_no_failures": not any(row.get("failure_status") for row in runs),
        "final_all_valid": sum(row["invalid_decoder_proposals"] for row in runs) == 0,
        "final_valid_calls_equal_proposals_and_budget": all(
            row["valid_objective_calls"] == row["proposals"] == row["budget"] == 5000
            for row in runs),
        "each_role_method_source_has_exactly_10_seeds": role_cells_exact,
        "fixed_and_tuned_role_configurations_exact": role_configs_exact,
        "all_initial_decodes_match": all(not row["initial_decode_changed"] for row in training + runs),
        "initial_physical_tuples_coupled": coupled,
        "all_retained_tuples_feasible": bool(feasibility),
        "run_incumbents_reevaluated": max(run_errors) <= 1e-12,
        "checkpoint_incumbents_reevaluated": max(trace_errors) <= 1e-12,
        "exact_witnesses_reevaluated": max(witness_errors) <= 1e-12,
        "trace_best_monotone": bool(monotone_best),
        "trace_counters_monotone": bool(monotone_counters),
        "last_checkpoint_matches_final": all(abs(
            sorted(trace_by_run[row["run_id"]], key=lambda x: x["proposals"])[-1]["best_value"] -
            row["best_value"]) <= 1e-14 for row in runs),
        "protocol_hashes_match": sha256(args.protocol) == train_env["protocol_sha256"] == final_env["protocol_sha256"],
        "execution_manifest_hashes_match": sha256(args.execution_manifest) == train_env["execution_code_manifest_sha256"] == final_env["execution_code_manifest_sha256"],
        "execution_manifest_files_verify": verify_manifest(args.execution_manifest,
                                                              Path(__file__).resolve().parent),
        "choices_hash_matches_final": sha256(args.training_dir / "FROZEN_ENHANCEMENT_CHOICES.json") == final_env["choices_sha256"],
        "scramble_hash_matches": train_env["scramble_manifest_sha256"] == final_env["scramble_manifest_sha256"],
        "scramble_manifest_files_verify": actual_map_manifest_hash == train_env["scramble_manifest_sha256"],
        "all_18_scramble_record_hashes_match": map_record_hashes_match,
        "training_evaluation_ids_disjoint": not ({row["instance_id"] for row in training} &
                                                   {row["instance_id"] for row in runs}),
    }
    if not all(checks.values()):
        raise SystemExit("integrity audit failed: " + ", ".join(key for key, value in checks.items() if not value))

    primary = []
    source_rows = []
    order = []
    for arm, reference_encoding in (("fixed", "scramble"), ("tuned", "key")):
        role = f"{arm}_role"
        for optimizer in ("cma", "de", "pso"):
            for focal_encoding in ("block", "lex"):
                order.append((arm, optimizer, focal_encoding, reference_encoding))
    for contrast_index, (arm, optimizer, focal_encoding, reference_encoding) in enumerate(order):
        role = f"{arm}_role"
        selected = [row for row in runs if row[role] and row["optimizer"] == optimizer and
                    row["encoding"] in (focal_encoding, reference_encoding)]
        means = grouped_mean(selected, ("index", "encoding"), "best_value")
        focal = np.array([means[(index, focal_encoding)] for index in range(12)])
        reference = np.array([means[(index, reference_encoding)] for index in range(12)])
        differences = focal - reference
        lower, upper = bootstrap_ci(differences, BOOTSTRAP_SEED + contrast_index)
        extreme, assignments, pvalue = exact_signflip(differences)
        loo = (differences.sum() - differences) / 11
        primary.append({
            "contrast_index": contrast_index, "arm": arm, "optimizer": optimizer,
            "focal_encoding": focal_encoding, "reference_encoding": reference_encoding,
            "contrast": f"{focal_encoding}_minus_{reference_encoding}",
            "source_count": 12, "mean_focal": float(focal.mean()),
            "mean_reference": float(reference.mean()),
            "mean_difference": float(differences.mean()), "ci95_lower": lower,
            "ci95_upper": upper, "exact_extreme_assignments": extreme,
            "exact_total_assignments": assignments, "exact_signflip_p": pvalue,
            "reference_wins": int(np.sum(differences > TOLERANCE)),
            "ties": int(np.sum(np.abs(differences) <= TOLERANCE)),
            "focal_wins": int(np.sum(differences < -TOLERANCE)),
            "mean_relative_reference_reduction": float(np.mean(differences / focal)),
            "loo_mean_min": float(loo.min()), "loo_mean_max": float(loo.max()),
        })
        for index in range(12):
            source_rows.append({
                "contrast_index": contrast_index, "arm": arm, "optimizer": optimizer,
                "contrast": f"{focal_encoding}_minus_{reference_encoding}",
                "index": index, "instance_id": 260926101 + index,
                "focal_mean": focal[index], "reference_mean": reference[index],
                "difference": differences[index],
            })
    adjusted = holm_adjust([row["exact_signflip_p"] for row in primary])
    for row, value in zip(primary, adjusted):
        row["holm_adjusted_p_12"] = value

    method_rows = []
    for arm in ("fixed", "tuned"):
        role = f"{arm}_role"
        for optimizer in ("cma", "de", "pso"):
            for encoding in ("block", "lex", "key", "scramble"):
                subset = [row for row in runs if row[role] and row["optimizer"] == optimizer and
                          row["encoding"] == encoding]
                per_source = grouped_mean(subset, ("index",), "best_value")
                method_rows.append({"arm": arm, "optimizer": optimizer,
                                    "encoding": encoding, "method": f"{encoding}_{optimizer}",
                                    "configuration": subset[0]["configuration"],
                                    "parameter_value": subset[0]["parameter_value"],
                                    "mean_objective": float(np.mean(list(per_source.values()))),
                                    "sd_across_sources": float(np.std(list(per_source.values()), ddof=1))})
    ils_sources = grouped_mean([row for row in runs if row["method"] == "ils"], ("index",), "best_value")
    method_rows.append({"arm": "reference", "optimizer": "ils", "encoding": "direct",
                        "method": "ils", "configuration": 0, "parameter_value": "",
                        "mean_objective": float(np.mean(list(ils_sources.values()))),
                        "sd_across_sources": float(np.std(list(ils_sources.values()), ddof=1))})

    selected_rows = []
    for method, item in sorted(choices["selected"].items()):
        encoding, optimizer = method.rsplit("_", 1)
        selected_rows.append({"method": method, "optimizer": optimizer, "encoding": encoding,
                              **item})

    checkpoint_rows = []
    for arm in ("fixed", "tuned"):
        role = f"{arm}_role"
        eligible_ids = {row["run_id"] for row in runs if row[role]}
        for optimizer in ("cma", "de", "pso"):
            for encoding in ("block", "lex", "key", "scramble"):
                method = f"{encoding}_{optimizer}"
                subset = [row for row in traces if row["run_id"] in eligible_ids and row["method"] == method]
                for checkpoint in CHECKPOINTS:
                    current = [row for row in subset if row["proposals"] == checkpoint]
                    checkpoint_rows.append({
                        "arm": arm, "method": method, "checkpoint": checkpoint,
                        "mean_best_objective": float(np.mean([row["best_value"] for row in current])),
                        "mean_unique_tuples": float(np.mean([row["unique_tuples"] for row in current])),
                        "mean_unique_subsets": float(np.mean([row["unique_subsets"] for row in current])),
                        "mean_duplicate_tuple_rate": float(np.mean([row["duplicate_tuple_proposals"] / checkpoint for row in current])),
                        "mean_duplicate_subset_rate": float(np.mean([row["duplicate_subset_proposals"] / checkpoint for row in current])),
                        "mean_elapsed_seconds": float(np.mean([row["elapsed_seconds"] for row in current])),
                    })
    ils_runs = [row for row in runs if row["method"] == "ils"]
    ils_diagnostics = {
        "runs": len(ils_runs),
        "mean_local_optima_reached": float(np.mean([row["parameters"]["local_optima_reached"] for row in ils_runs])),
        "mean_perturbations": float(np.mean([row["parameters"]["perturbations"] for row in ils_runs])),
        "runs_with_zero_perturbations": sum(row["parameters"]["perturbations"] == 0 for row in ils_runs),
    }

    write_csv(args.output / "primary_contrasts.csv", primary)
    write_csv(args.output / "primary_source_effects.csv", source_rows)
    write_csv(args.output / "arm_method_means.csv", method_rows)
    write_csv(args.output / "selected_configurations.csv", selected_rows)
    write_csv(args.output / "checkpoint_diagnostics.csv", checkpoint_rows)

    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.1), sharex=True)
    for axis, arm, title in zip(axes, ("fixed", "tuned"),
                                ("(a) Fixed settings: rank - scramble",
                                 "(b) Tuned settings: scalar - keys")):
        values = [row for row in primary if row["arm"] == arm]
        y = np.arange(len(values))
        means = np.array([row["mean_difference"] for row in values])
        lower = means - np.array([row["ci95_lower"] for row in values])
        upper = np.array([row["ci95_upper"] for row in values]) - means
        colors = ["#276FBF" if row["focal_encoding"] == "block" else "#D95F02" for row in values]
        for position, mean, left, right, color in zip(y, means, lower, upper, colors):
            axis.errorbar(mean, position, xerr=np.array([[left], [right]]), fmt="o",
                          color=color, ecolor=color, markersize=5,
                          elinewidth=1.5, capsize=3, zorder=3)
        axis.axvline(0, color="0.35", linewidth=0.8)
        axis.set_yticks(y, [f"{row['optimizer'].upper()} {row['focal_encoding']}" for row in values])
        axis.invert_yaxis(); axis.set_title(title); axis.grid(axis="x", alpha=0.2)
        axis.set_xlabel("Mean objective difference")
    fig.tight_layout()
    fig.savefig(args.output / "figure7_rank_order_primary_effects.png", dpi=240)
    fig.savefig(args.output / "figure7_rank_order_primary_effects.pdf")
    plt.close(fig)

    audit = {
        "status": "passed", "checks": checks, "check_count": len(checks),
        "all_checks_passed": all(checks.values()),
        "training_unique_runs": len(training), "training_proposals": sum(row["proposals"] for row in training),
        "final_unique_runs": len(runs), "final_proposals": sum(row["proposals"] for row in runs),
        "total_unique_runs": len(training) + len(runs),
        "total_proposals": sum(row["proposals"] for row in training + runs),
        "primary_contrasts": len(primary), "primary_holm_family": 12,
        "bootstrap_resamples": 10_000, "bootstrap_base_seed": BOOTSTRAP_SEED,
        "ils_diagnostics": ils_diagnostics,
        "input_sha256": {
            "training_runs.jsonl": sha256(args.training_dir / "training_runs.jsonl"),
            "training_traces.jsonl": sha256(args.training_dir / "training_traces.jsonl"),
            "final_runs.jsonl": sha256(args.final_dir / "final_runs.jsonl"),
            "final_traces.jsonl": sha256(args.final_dir / "final_traces.jsonl"),
            "protocol": sha256(args.protocol), "execution_manifest": sha256(args.execution_manifest),
            "choices": sha256(args.training_dir / "FROZEN_ENHANCEMENT_CHOICES.json"),
        },
    }
    (args.output / "integrity_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    manifest = args.output / "MANIFEST.sha256"
    manifest.write_text("".join(f"{sha256(path)}  {path.name}\n" for path in sorted(args.output.iterdir())
                                if path.is_file() and path != manifest))
    print(json.dumps({"audit": audit, "primary": primary, "methods": method_rows}, indent=2))


if __name__ == "__main__":
    main()
