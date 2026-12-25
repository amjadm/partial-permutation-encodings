#!/usr/bin/env python3
"""Frozen-protocol integrity audit and statistical analysis for Article 01 v2."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from math import floor
from pathlib import Path

import numpy as np
import pandas as pd

from encoding_eval.experiments import Instance
from encoding_eval.v2_benchmarks import SELECTED_TSPLIB, load_tsplib
from run_v2_final import LONG_NAMES, LONG_RATIOS, METHODS, PATH_IDS, PATH_SIZES, RATIOS, SEEDS


BOOTSTRAP_SEED = 2026091401
BOOTSTRAP_RESAMPLES = 10_000


def bootstrap_mean_ci(values: np.ndarray, seed: int,
                      resamples: int = BOOTSTRAP_RESAMPLES) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("values must be a nonempty vector")
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(resamples, len(values)), replace=True).mean(axis=1)
    return tuple(float(x) for x in np.quantile(draws, (0.025, 0.975)))


def exact_signflip_pvalue(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) == 0 or len(values) > 20:
        raise ValueError("sign-flip input must contain 1..20 paired values")
    observed = abs(float(values.mean()))
    statistics = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        statistics.append(abs(float(np.mean(values * np.asarray(signs)))))
    return float(np.mean(np.asarray(statistics) >= observed - 1e-15))


def holm_adjust(pvalues: list[float]) -> list[float]:
    if any(not 0 <= p <= 1 for p in pvalues):
        raise ValueError("p-values must lie in [0,1]")
    order = np.argsort(pvalues, kind="stable")
    adjusted = np.empty(len(pvalues), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return [float(x) for x in adjusted]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(path: Path, base: Path) -> bool:
    for line in path.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        if sha256(base / relative) != expected:
            return False
    return True


def rounded_k(n: int, ratio: float) -> int:
    return max(1, floor(ratio * n + 0.5))


def instance_condition(frame: pd.DataFrame) -> pd.Series:
    return np.where(frame.family == "path",
                    "path_n" + frame.n.astype(str) + "_k" + frame.k.astype(str),
                    "tsplib_r" + frame.ratio.map(lambda x: f"{x:g}"))


def load_instances(instance_path: Path, tsplib_dir: Path):
    records = json.loads(instance_path.read_text(encoding="utf-8"))
    instances, exact = {}, {}
    for record in records:
        if record["family"] == "path":
            instance = Instance("path", record["n"], record["instance_id"],
                                tuple(record["node_values"]),
                                edge_values=tuple(tuple(row) for row in record["edge_values"]))
            instances[record["instance_key"]] = instance
            for k, item in record["exact_optima"].items():
                exact[(record["instance_key"], int(k))] = item
        else:
            instances[record["instance_key"]] = load_tsplib(
                tsplib_dir / f"{record['name']}.tsp", record["instance_id"])
    return instances, exact, records


def expected_tasks() -> set[tuple]:
    expected = set()
    for n in PATH_SIZES:
        for instance_id in PATH_IDS:
            for ratio in RATIOS:
                k = rounded_k(n, ratio)
                for method in METHODS:
                    for seed in SEEDS:
                        expected.add(("path", f"path:{n}:{instance_id}", ratio, k, method, seed,
                                      5000))
    for instance_id, name in enumerate(SELECTED_TSPLIB):
        n = int(name[-3:]) - 1 if name[-3:].isdigit() else int(name[-2:]) - 1
        for ratio in RATIOS:
            k = rounded_k(n, ratio)
            budget = 20000 if name in LONG_NAMES and ratio in LONG_RATIOS else 5000
            for method in METHODS:
                for seed in SEEDS:
                    expected.add(("tsplib", f"tsplib:{name}", ratio, k, method, seed, budget))
    return expected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--training-dir", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--code-manifest", required=True, type=Path)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--tsplib", required=True, type=Path)
    args = parser.parse_args()
    output = args.run_dir
    runs = pd.DataFrame(read_jsonl(output / "final_runs.jsonl"))
    traces = pd.DataFrame(read_jsonl(output / "final_traces.jsonl"))
    environment = json.loads((output / "environment.json").read_text())
    choices_path = args.training_dir / "FROZEN_V2_CMA_CHOICES.json"
    choices = json.loads(choices_path.read_text())
    instances, exact, instance_records = load_instances(
        output / "instances.json", args.tsplib)
    exact_witness_errors = []
    for (instance_key, _k), item in exact.items():
        exact_witness_errors.append(abs(
            instances[instance_key].objective(tuple(item["witness"])) - item["value"]))

    actual_grid = set(runs[["family", "instance_key", "ratio", "k", "method", "seed",
                            "budget"]].itertuples(index=False, name=None))
    expected_grid = expected_tasks()
    trace_keys = set(zip(traces.run_id, traces.proposals))
    expected_trace_keys = set()
    for row in runs.itertuples(index=False):
        checkpoints = (1, 100, 500, 1000, 2000, 5000, 10000, 20000) if row.budget == 20000 \
            else (1, 100, 500, 1000, 2000, 5000)
        expected_trace_keys.update((row.run_id, point) for point in checkpoints)

    run_errors, trace_errors = [], []
    feasible = True
    for row in runs.itertuples(index=False):
        candidate = tuple(row.best_physical_tuple)
        for retained in (row.initial_physical_tuple, row.initial_decoded_physical_tuple,
                         row.final_physical_tuple, row.best_physical_tuple):
            retained = tuple(retained)
            feasible &= (len(retained) == row.k and len(set(retained)) == row.k and
                         all(0 <= item < row.n for item in retained))
        value = instances[row.instance_key].objective(candidate)
        run_errors.append(abs(value - row.best_value))
    for row in traces.itertuples(index=False):
        candidate = tuple(row.best_physical_tuple)
        feasible &= (len(candidate) == row.k and len(set(candidate)) == row.k and
                     all(0 <= item < instances[row.instance_key].n for item in candidate))
        value = instances[row.instance_key].objective(candidate)
        trace_errors.append(abs(value - row.best_value))

    monotone = True
    counter_monotone = True
    for _run_id, group in traces.groupby("run_id", sort=False):
        group = group.sort_values("proposals")
        monotone &= bool(np.all(np.diff(group.best_value) <= 1e-14))
        for column in ("valid_objective_calls", "invalid_decoder_proposals", "unique_tuples",
                       "unique_subsets", "duplicate_tuple_proposals",
                       "duplicate_subset_proposals", "boundary_repaired_proposals",
                       "decoder_seconds", "objective_seconds", "elapsed_seconds"):
            counter_monotone &= bool(np.all(np.diff(group[column]) >= -1e-15))

    checks = {
        "run_rows_19800": len(runs) == 19800,
        "trace_rows_120120": len(traces) == 120120,
        "unique_run_ids": runs.run_id.nunique() == 19800,
        "complete_exact_run_grid": actual_grid == expected_grid,
        "complete_exact_checkpoint_grid": trace_keys == expected_trace_keys,
        "no_failures": not runs.failure_status.fillna("").astype(bool).any(),
        "proposal_total_108900000": int(runs.proposals.sum()) == 108_900_000,
        "row_budget_accounting": bool((runs.proposals == runs.proposal_budget).all()),
        "valid_plus_invalid_accounting": bool(((runs.valid_objective_calls +
                                                  runs.invalid_decoder_proposals) ==
                                                 runs.proposals).all()),
        "all_proposals_valid": int(runs.invalid_decoder_proposals.sum()) == 0,
        "trace_accounting": bool(((traces.valid_objective_calls +
                                    traces.invalid_decoder_proposals) == traces.proposals).all()),
        "trace_best_monotone": bool(monotone),
        "trace_counters_monotone": bool(counter_monotone),
        "run_best_reevaluation": max(run_errors) <= 1e-12,
        "checkpoint_best_reevaluation": max(trace_errors) <= 1e-12,
        "stored_exact_dp_witness_reevaluation": max(exact_witness_errors) <= 1e-12,
        "all_retained_candidates_feasible_and_in_bounds": bool(feasible),
        "run_final_matches_last_checkpoint": bool(np.allclose(
            runs.set_index("run_id").best_value.sort_index(),
            traces.sort_values("proposals").groupby("run_id").tail(1)
            .set_index("run_id").best_value.sort_index(), atol=1e-14, rtol=0)),
        "initial_physical_candidates_coupled": int(runs.groupby(
            ["family", "instance_key", "ratio", "k", "seed"])
            .initial_physical_tuple.apply(lambda x: len({tuple(v) for v in x})).max()) == 1,
        "training_final_ids_disjoint": not set((1000, 1001, 1002)) & set(
            runs[runs.family == "path"].instance_id.unique()),
        "instance_record_count_60": len(instance_records) == 60,
        "protocol_hash": sha256(args.protocol) == environment["protocol_sha256"],
        "choices_hash": sha256(choices_path) == environment["choices_sha256"],
        "choices_protocol_hash": choices["protocol_sha256"] == environment["protocol_sha256"],
        "execution_manifest_hash": sha256(args.code_manifest) ==
        environment["execution_code_manifest_sha256"],
        "execution_manifest_files": verify_manifest(
            args.code_manifest, Path(__file__).resolve().parent),
        "source_manifest_hash": sha256(args.source_manifest) ==
        environment["data_source_manifest_sha256"],
        "source_manifest_files": verify_manifest(args.source_manifest,
                                                   args.source_manifest.parent),
    }

    # Every main comparison row is reconstructed from its own 5,000 checkpoint.
    prefix = traces[traces.proposals == 5000].copy()
    run_meta = runs[["run_id", "n", "initial_decode_changed", "initial_physical_tuple",
                     "initial_decoded_physical_tuple"]]
    main = prefix.merge(run_meta, on="run_id", validate="one_to_one")
    main["condition"] = instance_condition(main)
    main["best_raw_length"] = np.nan
    main["published_full_optimum"] = np.nan
    main["full_tour_relative_gap"] = np.nan
    main["exact_path_optimum"] = np.nan
    main["exact_path_gap"] = np.nan
    for index, row in main.iterrows():
        candidate = tuple(row.best_physical_tuple)
        if row.family == "tsplib":
            instance = instances[row.instance_key]
            raw = instance.raw_length(candidate)
            main.at[index, "best_raw_length"] = raw
            if row.ratio == 1.0:
                main.at[index, "published_full_optimum"] = instance.published_optimum
                main.at[index, "full_tour_relative_gap"] = (
                    raw - instance.published_optimum) / instance.published_optimum
        elif row.n == 12:
            optimum = exact[(row.instance_key, row.k)]["value"]
            main.at[index, "exact_path_optimum"] = optimum
            main.at[index, "exact_path_gap"] = row.best_value - optimum
    checks["main_prefix_rows_19800"] = len(main) == 19800
    checks["main_prefix_no_negative_exact_gap"] = float(main.exact_path_gap.min()) >= -1e-12
    checks["main_prefix_no_negative_full_gap"] = float(main.full_tour_relative_gap.min()) >= -1e-12
    serial_main = main.copy()
    for column in ("best_physical_tuple", "initial_physical_tuple",
                   "initial_decoded_physical_tuple"):
        serial_main[column] = serial_main[column].map(json.dumps)
    serial_main.to_csv(output / "main_5000_runs.csv", index=False)

    per_instance = (main.groupby(
        ["family", "condition", "instance_key", "instance_name", "instance_id",
         "n", "ratio", "k", "method"], as_index=False)
        .agg(mean_objective=("best_value", "mean"),
             mean_valid_calls=("valid_objective_calls", "mean"),
             mean_invalid=("invalid_decoder_proposals", "mean"),
             mean_unique_tuples=("unique_tuples", "mean"),
             mean_unique_subsets=("unique_subsets", "mean"),
             mean_duplicate_tuple_rate=("duplicate_tuple_proposals", lambda x: x.mean() / 5000),
             mean_duplicate_subset_rate=("duplicate_subset_proposals", lambda x: x.mean() / 5000),
             mean_boundary_repair_rate=("boundary_repaired_proposals", lambda x: x.mean() / 5000),
             mean_decoder_seconds=("decoder_seconds", "mean"),
             mean_objective_seconds=("objective_seconds", "mean"),
             mean_elapsed_seconds=("elapsed_seconds", "mean"),
             initial_change_rate=("initial_decode_changed", "mean"),
             mean_exact_path_gap=("exact_path_gap", "mean"),
             mean_full_tour_relative_gap=("full_tour_relative_gap", "mean")))
    per_instance["rank_within_instance"] = per_instance.groupby(
        ["family", "condition", "instance_key"])["mean_objective"].rank(
        method="average", ascending=True)
    per_instance.to_csv(output / "per_instance_method_means.csv", index=False)

    condition_summary = (per_instance.groupby(
        ["family", "condition", "method"], as_index=False)
        .agg(mean_objective=("mean_objective", "mean"),
             median_objective=("mean_objective", "median"),
             sd_across_instances=("mean_objective", "std"),
             mean_instance_rank=("rank_within_instance", "mean"),
             mean_unique_tuples=("mean_unique_tuples", "mean"),
             mean_unique_subsets=("mean_unique_subsets", "mean"),
             mean_duplicate_tuple_rate=("mean_duplicate_tuple_rate", "mean"),
             mean_duplicate_subset_rate=("mean_duplicate_subset_rate", "mean"),
             mean_boundary_repair_rate=("mean_boundary_repair_rate", "mean"),
             mean_decoder_seconds=("mean_decoder_seconds", "mean"),
             mean_objective_seconds=("mean_objective_seconds", "mean"),
             mean_elapsed_seconds=("mean_elapsed_seconds", "mean"),
             initial_change_rate=("initial_change_rate", "mean"),
             mean_exact_path_gap=("mean_exact_path_gap", "mean"),
             mean_full_tour_relative_gap=("mean_full_tour_relative_gap", "mean"),
             instance_count=("instance_key", "size"),
             n_min=("n", "min"), n_max=("n", "max"),
             k_min=("k", "min"), k_max=("k", "max"),
             selection_ratio=("ratio", "first")))
    condition_summary.to_csv(output / "condition_method_summary.csv", index=False)

    indexed = per_instance.set_index(["family", "condition", "instance_key", "method"])
    primary_rows, difference_rows = [], []
    contrast_index = 0
    for domain, family, condition in (
        ("generated_path_n12_k6", "path", "path_n12_k6"),
        ("tsplib_half_selection", "tsplib", "tsplib_r0.5"),
    ):
        instance_keys = sorted(per_instance[(per_instance.family == family) &
                                            (per_instance.condition == condition)].instance_key.unique())
        for algorithm in ("cma", "de", "pso"):
            for scalar in ("block", "lex"):
                scalar_method, key_method = f"{scalar}_{algorithm}", f"key_{algorithm}"
                values = np.array([
                    indexed.loc[(family, condition, key, scalar_method), "mean_objective"] -
                    indexed.loc[(family, condition, key, key_method), "mean_objective"]
                    for key in instance_keys])
                low, high = bootstrap_mean_ci(values, BOOTSTRAP_SEED + contrast_index)
                pvalue = exact_signflip_pvalue(values)
                primary_rows.append({"domain": domain, "family": family,
                                     "condition": condition, "algorithm": algorithm,
                                     "contrast": f"{scalar}_minus_key",
                                     "scalar_method": scalar_method, "key_method": key_method,
                                     "mean_difference": values.mean(),
                                     "bootstrap_95_low": low, "bootstrap_95_high": high,
                                     "exact_signflip_p": pvalue, "instance_count": len(values),
                                     "bootstrap_seed": BOOTSTRAP_SEED + contrast_index,
                                     "bootstrap_resamples": BOOTSTRAP_RESAMPLES})
                difference_rows.extend(
                    {"domain": domain, "condition": condition, "algorithm": algorithm,
                     "contrast": f"{scalar}_minus_key", "instance_key": key,
                     "paired_difference": value}
                    for key, value in zip(instance_keys, values))
                contrast_index += 1
    adjusted = holm_adjust([row["exact_signflip_p"] for row in primary_rows])
    for row, value in zip(primary_rows, adjusted):
        row["holm_adjusted_p_12"] = value
    pd.DataFrame(primary_rows).to_csv(output / "primary_contrasts.csv", index=False)
    pd.DataFrame(difference_rows).to_csv(output / "primary_paired_differences.csv", index=False)

    # Exploratory representation contrasts for every condition and continuous optimizer.
    exploratory = []
    pairs = (("block", "key"), ("lex", "key"), ("block", "lex"))
    contrast_index = 100
    for keys, group in per_instance.groupby(["family", "condition"]):
        family, condition = keys
        n = group.n.iloc[0] if group.n.nunique() == 1 else None
        ratio = group.ratio.iloc[0]
        k = group.k.iloc[0] if group.k.nunique() == 1 else None
        instance_keys = sorted(group.instance_key.unique())
        for algorithm in ("cma", "de", "pso"):
            for left, right in pairs:
                values = np.array([
                    indexed.loc[(family, condition, key, f"{left}_{algorithm}"), "mean_objective"] -
                    indexed.loc[(family, condition, key, f"{right}_{algorithm}"), "mean_objective"]
                    for key in instance_keys])
                low, high = bootstrap_mean_ci(values, BOOTSTRAP_SEED + contrast_index)
                exploratory.append({"family": family, "condition": condition, "n": n,
                                    "ratio": ratio, "k": k, "algorithm": algorithm,
                                    "contrast": f"{left}_minus_{right}",
                                    "mean_difference": values.mean(),
                                    "bootstrap_95_low": low, "bootstrap_95_high": high,
                                    "instance_count": len(values), "analysis_role": "exploratory"})
                contrast_index += 1
    pd.DataFrame(exploratory).to_csv(output / "exploratory_representation_contrasts.csv",
                                     index=False)

    # Difference-in-differences for block/key and lex/key effects between optimizers.
    interactions = []
    for keys, group in per_instance.groupby(["family", "condition"]):
        family, condition = keys
        n = group.n.iloc[0] if group.n.nunique() == 1 else None
        ratio = group.ratio.iloc[0]
        k = group.k.iloc[0] if group.k.nunique() == 1 else None
        instance_keys = sorted(group.instance_key.unique())
        for scalar in ("block", "lex"):
            for left_alg, right_alg in itertools.combinations(("cma", "de", "pso"), 2):
                values = []
                for key in instance_keys:
                    left = (indexed.loc[(family, condition, key, f"{scalar}_{left_alg}"),
                                        "mean_objective"] -
                            indexed.loc[(family, condition, key, f"key_{left_alg}"),
                                        "mean_objective"])
                    right = (indexed.loc[(family, condition, key, f"{scalar}_{right_alg}"),
                                         "mean_objective"] -
                             indexed.loc[(family, condition, key, f"key_{right_alg}"),
                                         "mean_objective"])
                    values.append(left - right)
                values = np.asarray(values)
                low, high = bootstrap_mean_ci(values, BOOTSTRAP_SEED + contrast_index)
                interactions.append({"family": family, "condition": condition, "n": n,
                                     "ratio": ratio, "k": k, "representation_contrast":
                                     f"{scalar}_minus_key", "optimizer_contrast":
                                     f"{left_alg}_minus_{right_alg}",
                                     "mean_difference_in_differences": values.mean(),
                                     "bootstrap_95_low": low, "bootstrap_95_high": high,
                                     "instance_count": len(values), "analysis_role": "exploratory"})
                contrast_index += 1
    pd.DataFrame(interactions).to_csv(output / "exploratory_optimizer_interactions.csv",
                                      index=False)

    traces_with_n = traces.merge(runs[["run_id", "n"]], on="run_id", validate="many_to_one")
    traces_with_n["condition"] = instance_condition(traces_with_n)
    convergence = (traces_with_n
        .groupby(["family", "condition", "ratio", "method", "proposals"],
                 as_index=False)
        .agg(mean_best_value=("best_value", "mean"),
             median_best_value=("best_value", "median"),
             mean_unique_tuples=("unique_tuples", "mean"),
             mean_unique_subsets=("unique_subsets", "mean"),
             mean_duplicate_tuple_rate=("duplicate_tuple_proposals", lambda x: x.mean()),
             mean_elapsed_seconds=("elapsed_seconds", "mean"),
             run_count=("run_id", "size")))
    convergence["mean_duplicate_tuple_rate"] /= convergence.proposals
    convergence.to_csv(output / "convergence_summary.csv", index=False)

    long_traces = traces[traces.budget == 20000]
    long_rows = []
    for keys, group in long_traces[long_traces.proposals.isin((5000, 10000, 20000))].groupby(
            ["instance_name", "ratio", "k", "method", "proposals"]):
        name, ratio, k, method, proposals = keys
        long_rows.append({"instance_name": name, "ratio": ratio, "k": k,
                          "method": method, "proposals": proposals,
                          "mean_best_value": group.best_value.mean(),
                          "mean_elapsed_seconds": group.elapsed_seconds.mean(),
                          "mean_unique_tuples": group.unique_tuples.mean(),
                          "mean_duplicate_tuple_rate": group.duplicate_tuple_proposals.mean()/proposals,
                          "seed_count": len(group)})
    pd.DataFrame(long_rows).to_csv(output / "long_budget_summary.csv", index=False)

    full = main[(main.family == "tsplib") & (main.ratio == 1.0)]
    full_summary = (full.groupby(["instance_name", "method"], as_index=False)
                    .agg(mean_raw_length=("best_raw_length", "mean"),
                         best_raw_length=("best_raw_length", "min"),
                         published_optimum=("published_full_optimum", "first"),
                         mean_relative_gap=("full_tour_relative_gap", "mean"),
                         best_relative_gap=("full_tour_relative_gap", "min")))
    full_summary.to_csv(output / "full_tour_known_optimum_summary.csv", index=False)

    precision = (main.groupby(["family", "condition", "method"], as_index=False)
                 .agg(run_count=("run_id", "size"),
                      initial_decode_changes=("initial_decode_changed", "sum"),
                      invalid_decoder_proposals=("invalid_decoder_proposals", "sum"),
                      mean_boundary_repair_rate=("boundary_repaired_proposals",
                                                 lambda x: x.mean()/5000)))
    precision["initial_decode_change_rate"] = (precision.initial_decode_changes /
                                                precision.run_count)
    precision.to_csv(output / "precision_and_boundary_accounting.csv", index=False)

    continuous = main[main.method.str.contains("_(?:cma|de|pso)$", regex=True)].copy()
    continuous["encoding"] = continuous.method.str.split("_").str[0]
    initial_by_size = (continuous.groupby(["family", "n", "encoding"], as_index=False)
                       .agg(run_count=("run_id", "size"),
                            initial_decode_changes=("initial_decode_changed", "sum"),
                            invalid_decoder_proposals=("invalid_decoder_proposals", "sum")))
    initial_by_size["initial_decode_change_rate"] = (
        initial_by_size.initial_decode_changes / initial_by_size.run_count)
    initial_by_size.to_csv(output / "initial_decode_changes_by_encoding_size.csv", index=False)

    ils_rows = []
    for row in runs[runs.method == "ils"].itertuples(index=False):
        params = row.parameters
        ils_rows.append({"family": row.family, "instance_name": row.instance_name,
                         "n": row.n, "ratio": row.ratio, "k": row.k,
                         "seed": row.seed, "budget": row.budget,
                         "local_optima_reached": params["local_optima_reached"],
                         "compound_perturbations": params["perturbations"],
                         "never_left_initial_descent": params["perturbations"] == 0})
    ils_frame = pd.DataFrame(ils_rows)
    ils_summary = (ils_frame.groupby(["family", "n", "ratio", "k", "budget"], as_index=False)
                   .agg(run_count=("seed", "size"),
                        mean_local_optima=("local_optima_reached", "mean"),
                        mean_compound_perturbations=("compound_perturbations", "mean"),
                        runs_never_leaving_initial_descent=("never_left_initial_descent", "sum")))
    ils_summary.to_csv(output / "ils_search_diagnostics.csv", index=False)

    overview = (condition_summary.groupby("method", as_index=False)
                .agg(equal_condition_mean_rank=("mean_instance_rank", "mean"),
                     condition_count=("condition", "size")))
    best_by_condition = condition_summary.groupby("condition").mean_instance_rank.transform("min")
    wins = condition_summary.assign(is_best=condition_summary.mean_instance_rank <= best_by_condition + 1e-12)
    win_counts = wins.groupby("method").is_best.sum()
    overview["conditions_best_mean_rank"] = overview.method.map(win_counts).fillna(0).astype(int)
    overview.to_csv(output / "exploratory_method_rank_overview.csv", index=False)

    # Source-cluster summaries preserve all cardinalities within each resampled source.
    pooled_rows = []
    pooled_index = 500
    source_method = (per_instance.groupby(["family", "instance_key", "method"], as_index=False)
                     .agg(equal_fraction_mean_objective=("mean_objective", "mean")))
    source_index = source_method.set_index(["family", "instance_key", "method"])
    for family in ("path", "tsplib"):
        source_keys = sorted(source_method[source_method.family == family].instance_key.unique())
        for comparator in ("ils", "brkga"):
            for method in METHODS:
                if method == comparator:
                    continue
                values = np.array([
                    source_index.loc[(family, key, method), "equal_fraction_mean_objective"] -
                    source_index.loc[(family, key, comparator), "equal_fraction_mean_objective"]
                    for key in source_keys])
                low, high = bootstrap_mean_ci(values, BOOTSTRAP_SEED + pooled_index)
                pooled_rows.append({"family": family, "method": method,
                                    "comparator": comparator,
                                    "method_minus_comparator": values.mean(),
                                    "source_cluster_bootstrap_95_low": low,
                                    "source_cluster_bootstrap_95_high": high,
                                    "physical_source_count": len(values),
                                    "fractions_averaged_within_source": 3,
                                    "analysis_role": "exploratory"})
                pooled_index += 1
    pd.DataFrame(pooled_rows).to_csv(
        output / "exploratory_source_cluster_baseline_contrasts.csv", index=False)

    audit = {
        "checks": checks, "all_checks_passed": all(checks.values()),
        "run_rows": len(runs), "trace_rows": len(traces),
        "proposal_total": int(runs.proposals.sum()),
        "valid_objective_calls": int(runs.valid_objective_calls.sum()),
        "invalid_decoder_proposals": int(runs.invalid_decoder_proposals.sum()),
        "failed_runs": int(runs.failure_status.fillna("").astype(bool).sum()),
        "initial_decode_changed_runs": int(runs.initial_decode_changed.sum()),
        "run_best_max_abs_reevaluation_error": max(run_errors),
        "checkpoint_best_max_abs_reevaluation_error": max(trace_errors),
        "exact_dp_witness_max_abs_reevaluation_error": max(exact_witness_errors),
        "primary_contrast_count": len(primary_rows),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_base_seed": BOOTSTRAP_SEED,
        "signflip_assignments_per_test": 2**12,
    }
    (output / "integrity_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    if not audit["all_checks_passed"]:
        raise SystemExit("integrity audit failed")


if __name__ == "__main__":
    main()
