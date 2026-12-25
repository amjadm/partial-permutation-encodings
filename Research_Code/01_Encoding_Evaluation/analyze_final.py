#!/usr/bin/env python3
"""Prospectively specified FINAL_V1 integrity checks and statistical summaries."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from encoding_eval.experiments import Instance, seeded_rng


ENCODINGS = ("block_cma", "lex_cma", "key_cma")
METHODS = ENCODINGS + ("direct", "uniform")
PILOT_RAW_SHA256 = {
    "pilot_runs.csv": "6cd09f25e169d3f6171e17587ca980ee3a76dc9eed6a6d2db808b3dd09232aea",
    "pilot_traces.csv": "8b54b228eb26c87b1b69887e2af3196352e21a02ddddc456a4fdd2fa7fa15dfd",
    "tuning_runs.csv": "2e87863fcd26b434fe0791b30c785b1c98e5246c37310a8b1dfd360101caca50",
    "tuning_traces.csv": "d85f240834e875cba5303c465d341a4ad87314aa867e3819a5e9f651a29358df",
    "instances_and_optima.json": "723478129ca07dca3b908f569997126f67a65bdb3e24ae04e9739e8177e8d4d9",
    "decoder_perturbations.csv": "7ff202cdca1e98b4936c9c027ff91e7f5861d9cfeed17872151125d3322eba14",
    "exact_adjacency.csv": "f909f19e704d65b834fc1112a0ca8fa0fd22897d28010a4a6b2c978aa2e27d5f",
    "numerical_samples.csv": "46a6c25a2cb4c885407950c9c8e8cbb50fefe1e583908f9bc9735849b84de64d",
}


def balanced_label_seed_variance(table: np.ndarray) -> tuple[float, float, float]:
    """Return MS_label, additive residual MS, and the blocked label component."""
    values = np.asarray(table, dtype=float)
    if values.shape != (3, 3):
        raise ValueError("expected a balanced 3-label by 3-seed table")
    grand = values.mean()
    label_means = values.mean(axis=1)
    seed_means = values.mean(axis=0)
    residuals = values - label_means[:, None] - seed_means[None, :] + grand
    ms_label = 3 * np.square(label_means - grand).sum() / 2
    ms_residual = np.square(residuals).sum() / 4
    return float(ms_label), float(ms_residual), float((ms_label - ms_residual) / 3)


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator,
                   draws: int = 10_000) -> tuple[float, float]:
    indices = rng.integers(0, len(values), size=(draws, len(values)))
    estimates = values[indices].mean(axis=1)
    return tuple(float(x) for x in np.quantile(estimates, (0.025, 0.975)))


def sign_flip_p(values: np.ndarray) -> float:
    observed = abs(float(values.mean()))
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(values))))
    statistics = np.abs((signs * values).mean(axis=1))
    return float(np.mean(statistics >= observed - 1e-15))


def instance_from_record(record: dict) -> Instance:
    def nested(value):
        return None if value is None else tuple(tuple(float(x) for x in row) for row in value)
    return Instance(
        record["family"], int(record["n"]), int(record["instance_id"]),
        None if record["node_values"] is None else tuple(float(x) for x in record["node_values"]),
        None if record["latent_order"] is None else tuple(int(x) for x in record["latent_order"]),
        nested(record["edge_values"]), nested(record["coordinates"]),
    )


def load_instances(path: Path) -> tuple[dict, dict]:
    records = json.loads(path.read_text())
    instances, optima = {}, {}
    for record in records:
        key = (record["family"], int(record["n"]), int(record["instance_id"]))
        instances[key] = instance_from_record(record)
        for k, value in record["optima"].items():
            optima[key + (int(k),)] = (float(value["value"]), tuple(value["witness"]))
    return instances, optima


def parse_tuple(raw: str) -> tuple[int, ...]:
    return tuple(int(x) for x in json.loads(raw))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    args = parser.parse_args()
    output, pilot = args.output.resolve(), args.pilot.resolve()
    training = pd.read_csv(output / "training_runs.csv", low_memory=False)
    final = pd.read_csv(output / "final_runs.csv", low_memory=False)
    boundary = pd.read_csv(output / "boundary_runs.csv", low_memory=False)
    training_trace = pd.read_csv(output / "training_traces.csv", low_memory=False)
    final_trace = pd.read_csv(output / "final_traces.csv", low_memory=False)
    boundary_trace = pd.read_csv(output / "boundary_traces.csv", low_memory=False)
    frozen_bytes = (output / "FROZEN_TRAINING_DECISIONS.json").read_bytes()
    frozen_hash = hashlib.sha256(frozen_bytes).hexdigest()
    frozen = json.loads(frozen_bytes)
    run_keys = ["family", "n", "k", "instance_id", "seed", "label_id", "method"]
    boundary_keys = run_keys + ["boundary_policy"]

    trace_sigma_repair_valid = True
    if "sigma0" not in training_trace.columns:
        trace_points_per_run = 5
        trace_sigma_repair_valid = len(training_trace) == len(training) * trace_points_per_run
        expected = training.loc[training.index.repeat(trace_points_per_run), run_keys].reset_index(drop=True)
        observed = training_trace[run_keys].reset_index(drop=True)
        trace_sigma_repair_valid &= expected.equals(observed)
        if not trace_sigma_repair_valid:
            raise RuntimeError("cannot safely restore sigma labels to training traces")
        training_trace["sigma0"] = np.repeat(training.sigma0.to_numpy(), trace_points_per_run)
        training_trace.to_csv(output / "training_traces.csv", index=False)

    training_instances, training_optima = load_instances(output / "training_instances_and_optima.json")
    final_instances, final_optima = load_instances(output / "final_instances_and_optima.json")

    def reevaluate(rows, instances, optima):
        max_best_error = max_optimum_error = 0.0
        max_stored_optimum_error = 0.0
        stored_witness_matches = True
        tuples_feasible = True
        for row in rows.itertuples(index=False):
            instance = instances[(row.family, row.n, row.instance_id)]
            best = parse_tuple(row.best_physical_tuple)
            witness = parse_tuple(row.optimum_witness)
            initial = parse_tuple(row.initial_physical_tuple)
            final_tuple = parse_tuple(row.final_physical_tuple)
            for candidate in (initial, final_tuple, best, witness):
                tuples_feasible &= (len(candidate) == row.k and len(set(candidate)) == row.k
                                    and all(0 <= item < row.n for item in candidate))
            max_best_error = max(max_best_error, abs(instance.objective(best) - row.best_value))
            max_optimum_error = max(max_optimum_error,
                                    abs(instance.objective(witness) - row.optimum))
            stored_value, stored_witness = optima[
                (row.family, row.n, row.instance_id, row.k)]
            max_stored_optimum_error = max(max_stored_optimum_error,
                                           abs(stored_value - row.optimum))
            stored_witness_matches &= witness == stored_witness
        return (max_best_error, max_optimum_error, max_stored_optimum_error,
                stored_witness_matches, tuples_feasible)

    training_errors = reevaluate(training, training_instances, training_optima)
    final_errors = reevaluate(final, final_instances, final_optima)
    boundary_errors = reevaluate(boundary, final_instances, final_optima)

    def monotone(trace, keys):
        ordered = trace.sort_values(keys + ["calls"])
        diffs = ordered.groupby(keys).best_value.diff()
        return bool((diffs.dropna() <= 1e-14).all())

    final_coupling = final.groupby(["family", "n", "k", "instance_id", "seed"])
    boundary_coupling = boundary.groupby(["family", "n", "k", "instance_id", "seed"])
    checks = {
        "training_rows_600": len(training) == 600,
        "final_rows_5400": len(final) == 5400,
        "boundary_rows_648": len(boundary) == 648,
        "training_calls_1000": bool((training.objective_calls == 1000).all()),
        "final_calls_2000": bool((final.objective_calls == 2000).all()),
        "boundary_calls_2000": bool((boundary.objective_calls == 2000).all()),
        "training_trace_rows": len(training_trace) == 600 * 5,
        "final_trace_rows": len(final_trace) == 5400 * 6,
        "boundary_trace_rows": len(boundary_trace) == 648 * 6,
        "training_trace_monotone": monotone(training_trace, run_keys + ["sigma0"]),
        "training_trace_sigma_repair_alignment": trace_sigma_repair_valid,
        "final_trace_monotone": monotone(final_trace, run_keys),
        "boundary_trace_monotone": monotone(boundary_trace, boundary_keys),
        "no_failures": bool(training.failure_status.isna().all() and
                            final.failure_status.isna().all() and
                            boundary.failure_status.isna().all()),
        "proposal_accounting": bool(
            (training.attempted_draws == training.objective_calls + training.rejected_draws).all()
            and (final.attempted_draws == final.objective_calls + final.rejected_draws).all()
            and (boundary.attempted_draws == boundary.objective_calls + boundary.rejected_draws).all()),
        "reflection_has_no_rejections": bool((boundary.rejected_draws == 0).all()),
        "final_initial_candidates_coupled": bool(
            (final_coupling.initial_physical_tuple.nunique() == 1).all()),
        "boundary_initial_candidates_coupled": bool(
            (boundary_coupling.initial_physical_tuple.nunique() == 1).all()),
        "all_five_final_methods": bool((final_coupling.method.nunique() == 5).all()),
        "all_three_boundary_encodings": bool((boundary_coupling.method.nunique() == 3).all()),
        "training_unique_run_rows": len(training.drop_duplicates(run_keys + ["sigma0"])) == 600,
        "final_unique_run_rows": len(final.drop_duplicates(run_keys)) == 5400,
        "boundary_unique_run_rows": len(boundary.drop_duplicates(boundary_keys)) == 648,
        "training_full_grid": bool((training.groupby(
            ["family", "n", "k", "method", "sigma0"]).size() == 4).all()),
        "final_full_grid": bool((final.groupby(
            ["family", "n", "k", "method"]).size() == 108).all()),
        "boundary_full_grid": bool((boundary.groupby(
            ["family", "n", "k", "method"]).size() == 108).all()),
        "no_float_changed_initial": not bool(training.float_initial_changed.any() or
                                             final.float_initial_changed.any() or
                                             boundary.float_initial_changed.any()),
        "no_training_final_id_overlap": set(training.instance_id).isdisjoint(final.instance_id),
        "final_objectives_in_unit_bounds": bool(final.best_value.between(-1e-12, 1 + 1e-12).all()),
        "no_negative_gap_beyond_tolerance": bool(
            min(training.gap.min(), final.gap.min(), boundary.gap.min()) >= -1e-10),
        "best_tuple_reevaluation": max(training_errors[0], final_errors[0], boundary_errors[0]) <= 1e-12,
        "optimum_witness_reevaluation": max(training_errors[1], final_errors[1], boundary_errors[1]) <= 1e-12,
        "row_optimum_matches_stored": max(training_errors[2], final_errors[2], boundary_errors[2]) <= 1e-15,
        "row_witness_matches_stored": bool(training_errors[3] and final_errors[3] and boundary_errors[3]),
        "all_retained_tuples_feasible": bool(training_errors[4] and final_errors[4] and boundary_errors[4]),
        "frozen_hash_matches_environment": frozen_hash == json.loads(
            (output / "environment.json").read_text())["frozen_decision_sha256"],
        "pilot_raw_files_preserved": all(
            hashlib.sha256((pilot / name).read_bytes()).hexdigest() == expected
            for name, expected in PILOT_RAW_SHA256.items()),
    }

    per_instance = (final.groupby(["family", "n", "k", "instance_id", "method"], as_index=False)
                    .agg(mean_gap=("gap", "mean"), success_rate=("success", "mean"),
                         mean_unique_tuples=("unique_tuples", "mean"),
                         mean_unique_subsets=("unique_subsets", "mean"),
                         mean_rejected_draws=("rejected_draws", "mean"),
                         mean_restarts=("restart_count", "mean"),
                         mean_wall_seconds=("wall_seconds", "mean"),
                         mean_decoder_seconds=("decoder_seconds", "mean")))
    per_instance.to_csv(output / "per_instance_method_means.csv", index=False)
    condition = (final.groupby(["family", "n", "k", "method"], as_index=False)
                 .agg(mean_gap=("gap", "mean"), median_gap=("gap", "median"),
                      success_rate=("success", "mean"),
                      mean_relative_gap=("relative_gap", "mean"),
                      mean_unique_tuples=("unique_tuples", "mean"),
                      mean_unique_subsets=("unique_subsets", "mean"),
                      mean_rejected_draws=("rejected_draws", "mean"),
                      mean_restarts=("restart_count", "mean"),
                      mean_wall_seconds=("wall_seconds", "mean"),
                      mean_decoder_seconds=("decoder_seconds", "mean")))
    condition.to_csv(output / "condition_method_summary.csv", index=False)

    indexed = per_instance.set_index(["family", "n", "k", "instance_id", "method"])
    rng_primary = seeded_rng(90, 1)
    primary = []
    for first in ("block_cma", "lex_cma"):
        values = np.array([
            indexed.loc[("path", 12, 6, iid, first), "mean_gap"] -
            indexed.loc[("path", 12, 6, iid, "key_cma"), "mean_gap"]
            for iid in range(200, 212)])
        low, high = bootstrap_mean(values, rng_primary)
        primary.append({"contrast": f"{first}_minus_key_cma", "n_instances": 12,
                        "mean_difference": values.mean(), "bootstrap_95_low": low,
                        "bootstrap_95_high": high, "exact_sign_flip_p": sign_flip_p(values)})
    order = sorted(range(2), key=lambda i: primary[i]["exact_sign_flip_p"])
    running = 0.0
    for rank, index in enumerate(order):
        adjusted = min(1.0, primary[index]["exact_sign_flip_p"] * (2 - rank))
        running = max(running, adjusted)
        primary[index]["holm_adjusted_p"] = running
    pd.DataFrame(primary).to_csv(output / "primary_contrasts.csv", index=False)

    secondary = []
    rng_secondary = seeded_rng(90, 2)
    conditions = per_instance[["family", "n", "k"]].drop_duplicates().itertuples(index=False)
    for family, n, k in conditions:
        for first, second in itertools.combinations(ENCODINGS, 2):
            values = np.array([
                indexed.loc[(family, n, k, iid, first), "mean_gap"] -
                indexed.loc[(family, n, k, iid, second), "mean_gap"]
                for iid in range(200, 212)])
            low, high = bootstrap_mean(values, rng_secondary)
            secondary.append({"family": family, "n": n, "k": k,
                              "contrast": f"{first}_minus_{second}",
                              "mean_difference": values.mean(),
                              "bootstrap_95_low": low, "bootstrap_95_high": high,
                              "analysis_role": "exploratory_pointwise"})
    pd.DataFrame(secondary).to_csv(output / "secondary_encoding_contrasts.csv", index=False)

    selected_lookup = {(c["family"], c["n"], c["k"]): c["selected_encoding"]
                       for c in frozen["conditions"]}
    selection_rows = []
    rng_selection = seeded_rng(90, 3)
    comparators = ENCODINGS
    for family, n, k in selected_lookup:
        selected_method = selected_lookup[(family, n, k)]
        for comparator in comparators:
            values = np.array([
                indexed.loc[(family, n, k, iid, selected_method), "mean_gap"] -
                indexed.loc[(family, n, k, iid, comparator), "mean_gap"]
                for iid in range(200, 212)])
            low, high = bootstrap_mean(values, rng_selection)
            selection_rows.append({"family": family, "n": n, "k": k,
                                   "selected_method": selected_method,
                                   "comparator": comparator,
                                   "mean_difference": values.mean(),
                                   "bootstrap_95_low": low, "bootstrap_95_high": high})
    pd.DataFrame(selection_rows).to_csv(output / "selection_lookup_validation.csv", index=False)

    # Equal-condition descriptive validation with family,n,instance cluster resampling.
    cluster_groups = sorted({(f, n) for f, n, _k in selected_lookup})
    aggregate_rows = []
    rng_cluster = seeded_rng(90, 4)
    for comparator in comparators:
        condition_instance_diffs = {}
        for family, n, k in selected_lookup:
            chosen = selected_lookup[(family, n, k)]
            for iid in range(200, 212):
                condition_instance_diffs[(family, n, k, iid)] = (
                    indexed.loc[(family, n, k, iid, chosen), "mean_gap"] -
                    indexed.loc[(family, n, k, iid, comparator), "mean_gap"])
        observed = np.mean(list(condition_instance_diffs.values()))
        bootstrap = []
        for _ in range(10_000):
            sampled_by_cluster = {
                group: rng_cluster.choice(range(200, 212), size=12, replace=True)
                for group in cluster_groups
            }
            condition_means = []
            for family, n, k in selected_lookup:
                sampled_ids = sampled_by_cluster[(family, n)]
                condition_means.append(np.mean([
                    condition_instance_diffs[(family, n, k, int(iid))] for iid in sampled_ids]))
            bootstrap.append(np.mean(condition_means))
        low, high = np.quantile(bootstrap, (0.025, 0.975))
        aggregate_rows.append({"comparator": comparator,
                               "equal_condition_mean_difference": observed,
                               "cluster_bootstrap_95_low": low,
                               "cluster_bootstrap_95_high": high,
                               "analysis_role": "descriptive_validation"})
    pd.DataFrame(aggregate_rows).to_csv(output / "selection_lookup_aggregate.csv", index=False)

    label_seed = (final.groupby(["family", "n", "k", "instance_id", "method", "label_id"],
                                as_index=False)
                  .agg(label_mean_gap=("gap", "mean"),
                       within_label_seed_variance=("gap", "var")))
    label_rows = []
    for key, group in label_seed.groupby(["family", "n", "k", "instance_id", "method"]):
        raw_variance = group.label_mean_gap.var(ddof=1)
        noise = group.within_label_seed_variance.mean() / 3
        raw_group = final
        for column, value in zip(("family", "n", "k", "instance_id", "method"), key):
            raw_group = raw_group[raw_group[column] == value]
        table = (raw_group.pivot(index="label_id", columns="seed", values="gap")
                 .sort_index().sort_index(axis=1).to_numpy())
        ms_label, ms_residual, blocked_component = balanced_label_seed_variance(table)
        label_rows.append(dict(zip(("family", "n", "k", "instance_id", "method"), key),
                               label_mean_range=group.label_mean_gap.max() - group.label_mean_gap.min(),
                               between_label_variance=raw_variance,
                               mean_within_label_seed_variance=group.within_label_seed_variance.mean(),
                               simple_noise_adjusted_label_variance=raw_variance - noise,
                               blocked_ms_label=ms_label,
                               blocked_ms_residual=ms_residual,
                               blocked_label_variance_component=blocked_component))
    label_table = pd.DataFrame(label_rows)
    label_table.to_csv(output / "relabeling_variance.csv", index=False)
    label_summary = (label_table.groupby(["family", "n", "k", "method"], as_index=False)
                     .agg(mean_label_range=("label_mean_range", "mean"),
                          mean_between_label_variance=("between_label_variance", "mean"),
                          mean_simple_noise_adjusted_variance=("simple_noise_adjusted_label_variance", "mean"),
                          mean_blocked_label_variance=("blocked_label_variance_component", "mean"),
                          positive_simple_estimates=("simple_noise_adjusted_label_variance", lambda x: int((x > 0).sum())),
                          positive_blocked_estimates=("blocked_label_variance_component", lambda x: int((x > 0).sum())),
                          instance_count=("instance_id", "size")))
    label_summary.to_csv(output / "relabeling_variance_summary.csv", index=False)
    label_method_summary = (label_table.groupby("method", as_index=False)
                            .agg(mean_label_range=("label_mean_range", "mean"),
                                 mean_between_label_variance=("between_label_variance", "mean"),
                                 mean_simple_noise_adjusted_variance=("simple_noise_adjusted_label_variance", "mean"),
                                 mean_blocked_label_variance=("blocked_label_variance_component", "mean"),
                                 positive_simple_estimates=("simple_noise_adjusted_label_variance", lambda x: int((x > 0).sum())),
                                 positive_blocked_estimates=("blocked_label_variance_component", lambda x: int((x > 0).sum())),
                                 record_count=("instance_id", "size")))
    label_method_summary.to_csv(output / "relabeling_variance_method_aggregate.csv", index=False)

    boundary_per = (boundary.groupby(["family", "n", "k", "instance_id", "method"], as_index=False)
                    .agg(reflection_mean_gap=("gap", "mean"),
                         reflection_failures=("failure_status", lambda x: x.notna().sum()),
                         reflection_mean_attempts=("attempted_draws", "mean")))
    boundary_rows = []
    rng_boundary = seeded_rng(90, 5)
    for row_key in boundary_per[["family", "n", "k", "method"]].drop_duplicates().itertuples(index=False):
        family, n, k, method = row_key
        values = []
        for iid in range(200, 212):
            reflected = boundary_per.set_index(
                ["family", "n", "k", "instance_id", "method"]).loc[
                    (family, n, k, iid, method), "reflection_mean_gap"]
            rejected = indexed.loc[(family, n, k, iid, method), "mean_gap"]
            values.append(reflected - rejected)
        values = np.array(values)
        low, high = bootstrap_mean(values, rng_boundary)
        boundary_rows.append({"family": family, "n": n, "k": k, "method": method,
                              "reflection_minus_rejection_mean_gap": values.mean(),
                              "bootstrap_95_low": low, "bootstrap_95_high": high,
                              "reflection_failure_count": int(boundary[
                                  (boundary.family == family) & (boundary.n == n) &
                                  (boundary.k == k) & (boundary.method == method)
                              ].failure_status.notna().sum()),
                              "reflection_total_rejections": int(boundary[
                                  (boundary.family == family) & (boundary.n == n) &
                                  (boundary.k == k) & (boundary.method == method)
                              ].rejected_draws.sum())})
    pd.DataFrame(boundary_rows).to_csv(output / "boundary_sensitivity.csv", index=False)

    audit = {
        "checks": checks, "all_checks_passed": all(checks.values()),
        "frozen_decision_sha256": frozen_hash,
        "training_best_reevaluation_max_abs_error": training_errors[0],
        "final_best_reevaluation_max_abs_error": final_errors[0],
        "boundary_best_reevaluation_max_abs_error": boundary_errors[0],
        "optimum_reevaluation_max_abs_error": max(training_errors[1], final_errors[1], boundary_errors[1]),
        "minimum_observed_gap": min(training.gap.min(), final.gap.min(), boundary.gap.min()),
        "training_total_objective_calls": int(training.objective_calls.sum()),
        "final_total_objective_calls": int(final.objective_calls.sum()),
        "boundary_total_objective_calls": int(boundary.objective_calls.sum()),
        "training_total_rejections": int(training.rejected_draws.sum()),
        "final_total_rejections": int(final.rejected_draws.sum()),
        "boundary_total_rejections": int(boundary.rejected_draws.sum()),
        "training_total_restarts": int(training.restart_count.sum()),
        "final_total_restarts": int(final.restart_count.sum()),
        "boundary_total_restarts": int(boundary.restart_count.sum()),
        "bootstrap_resamples": 10_000, "exact_sign_flip_assignments": 2**12,
        "analysis_seed_namespace": ["BASE_NAMESPACE", 90, "analysis_id"],
    }
    (output / "integrity_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
