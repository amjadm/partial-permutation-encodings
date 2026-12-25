#!/usr/bin/env python3
"""Integrity checks and descriptive summaries for archived PILOT_V1 outputs."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import pandas as pd


ENCODINGS = ("block_cma", "lex_cma", "key_cma")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    tuning = pd.read_csv(output / "tuning_runs.csv")
    pilot = pd.read_csv(output / "pilot_runs.csv")
    traces = pd.read_csv(output / "pilot_traces.csv")

    checks = {
        "tuning_rows_432": len(tuning) == 432,
        "pilot_rows_2430": len(pilot) == 2430,
        "all_pilot_calls_1000": bool((pilot.objective_calls == 1000).all()),
        "all_tuning_calls_512": bool((tuning.objective_calls == 512).all()),
        "no_failure_status": bool(pilot.failure_status.isna().all() and tuning.failure_status.isna().all()),
        "attempts_equal_calls_plus_rejections_pilot": bool(
            (pilot.attempted_draws == pilot.objective_calls + pilot.rejected_draws).all()),
        "attempts_equal_calls_plus_rejections_tuning": bool(
            (tuning.attempted_draws == tuning.objective_calls + tuning.rejected_draws).all()),
        "all_trace_points_present": len(traces) == 2430 * 5,
        "no_float_changed_initial_candidate": not bool(pilot.float_initial_changed.any()),
    }
    coupling_group = ["family", "n", "k", "instance_id", "seed"]
    coupling_counts = pilot.groupby(coupling_group).initial_physical_tuple.nunique()
    checks["initial_tuple_coupled_across_methods_and_labels"] = bool((coupling_counts == 1).all())

    expected_methods = set(ENCODINGS) | {"direct", "uniform"}
    method_counts = pilot.groupby(coupling_group).method.nunique()
    checks["all_five_methods_in_each_coupling_group"] = bool((method_counts == len(expected_methods)).all())

    per_instance = (pilot.groupby(["family", "n", "k", "instance_id", "method"], as_index=False)
                    .agg(mean_gap=("gap", "mean"), sd_gap=("gap", "std"),
                         success_rate=("success", "mean"),
                         mean_unique_tuples=("unique_tuples", "mean"),
                         mean_unique_subsets=("unique_subsets", "mean"),
                         mean_rejected_draws=("rejected_draws", "mean"),
                         mean_restarts=("restart_count", "mean")))
    per_instance.to_csv(output / "per_instance_method_means.csv", index=False)

    condition = (pilot.groupby(["family", "n", "k", "method"], as_index=False)
                 .agg(mean_gap=("gap", "mean"), median_gap=("gap", "median"),
                      success_rate=("success", "mean"),
                      mean_unique_tuples=("unique_tuples", "mean"),
                      mean_unique_subsets=("unique_subsets", "mean"),
                      mean_rejected_draws=("rejected_draws", "mean"),
                      total_rejected_draws=("rejected_draws", "sum"),
                      mean_restarts=("restart_count", "mean"),
                      failure_count=("failure_status", lambda x: x.notna().sum())))
    condition.to_csv(output / "condition_method_summary.csv", index=False)

    label = (pilot.groupby(["family", "n", "k", "method", "label_id"], as_index=False)
             .agg(mean_gap=("gap", "mean"), success_rate=("success", "mean"),
                  mean_unique_tuples=("unique_tuples", "mean")))
    label.to_csv(output / "label_condition_summary.csv", index=False)

    gate_rows = []
    indexed = per_instance.set_index(["family", "n", "k", "instance_id", "method"])
    for family, n, k in per_instance[["family", "n", "k"]].drop_duplicates().itertuples(index=False):
        for first, second in itertools.combinations(ENCODINGS, 2):
            differences = []
            for instance_id in (100, 101, 102):
                first_gap = indexed.loc[(family, n, k, instance_id, first), "mean_gap"]
                second_gap = indexed.loc[(family, n, k, instance_id, second), "mean_gap"]
                differences.append(float(first_gap - second_gap))
            positive = sum(value >= 0.02 for value in differences)
            negative = sum(value <= -0.02 for value in differences)
            gate_rows.append({"family": family, "n": n, "k": k,
                              "first_method": first, "second_method": second,
                              "difference_instance_100": differences[0],
                              "difference_instance_101": differences[1],
                              "difference_instance_102": differences[2],
                              "instances_ge_positive_0.02": positive,
                              "instances_le_negative_0.02": negative,
                              "repeated_threshold_same_sign": max(positive, negative) >= 2})
    pd.DataFrame(gate_rows).to_csv(output / "pilot_gate_pairwise_encoding_differences.csv", index=False)

    restart_reasons = {}
    for raw in pd.concat([tuning.termination_details, pilot.termination_details]).dropna():
        for event in json.loads(raw):
            for reason in event["criteria"]:
                restart_reasons[reason] = restart_reasons.get(reason, 0) + 1

    audit = {
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "pilot_failure_count": int(pilot.failure_status.notna().sum()),
        "tuning_failure_count": int(tuning.failure_status.notna().sum()),
        "pilot_total_rejected_draws": int(pilot.rejected_draws.sum()),
        "pilot_total_restarts": int(pilot.restart_count.sum()),
        "tuning_total_rejected_draws": int(tuning.rejected_draws.sum()),
        "tuning_total_restarts": int(tuning.restart_count.sum()),
        "restart_reason_event_counts": restart_reasons,
        "gate_threshold_conditions": int(sum(row["repeated_threshold_same_sign"] for row in gate_rows)),
    }

    diagnostic_path = output / "decoder_perturbations.csv"
    if diagnostic_path.exists():
        diagnostic = pd.read_csv(diagnostic_path)
        exact = pd.read_csv(output / "exact_adjacency.csv")
        numerical = pd.read_csv(output / "numerical_summary.csv")
        diagnostic_summary = (diagnostic.groupby(["n", "k", "decoder", "sigma"], as_index=False)
                              .agg(pair_count=("pair_id", "count"),
                                   decode_failure_count=("decode_status", lambda x: x.notna().sum()),
                                   mean_rejected_draws=("rejected_draws", "mean"),
                                   no_change_rate=("no_change", "mean"),
                                   mean_membership_distance=("membership_distance", "mean"),
                                   mean_common_items=("common_items", "mean"),
                                   mean_kendall_shared=("kendall_shared", "mean"),
                                   block_crossing_rate=("block_crossing", "mean"),
                                   mean_subset_abs_change=("subset_abs_change", "mean"),
                                   mean_order_abs_change=("order_abs_change", "mean"),
                                   mean_path_abs_change=("path_abs_change", "mean")))
        diagnostic_summary.to_csv(output / "decoder_perturbation_summary.csv", index=False)
        exact_summary = (exact.groupby(["n", "k", "decoder", "record_type"], as_index=False)
                         .agg(record_count=("sample_id", "count"),
                              mean_membership_distance=("membership_distance", "mean"),
                              mean_common_items=("common_items", "mean"),
                              mean_kendall_shared=("kendall_shared", "mean"),
                              block_crossing_rate=("block_crossing", "mean")))
        exact_summary.to_csv(output / "exact_adjacency_summary.csv", index=False)
        audit.update({
            "diagnostic_pair_count": len(diagnostic),
            "diagnostic_decode_failure_count": int(diagnostic.decode_status.notna().sum()),
            "exact_adjacency_record_count": len(exact),
            "numerical_condition_count": len(numerical),
            "numeric_endpoint_out_of_range_conditions": int(
                (numerical.endpoint_status == "out_of_range_rank").sum()),
            "numeric_endpoint_overflow_conditions": int(
                (numerical.endpoint_status == "overflow").sum()),
        })
    (output / "integrity_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
