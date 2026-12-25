#!/usr/bin/env python3
"""Independent stdlib recomputation of enhancement exact tests and Holm values."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--primary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    runs = [json.loads(line) for line in args.runs.read_text().splitlines() if line.strip()]
    stored = list(csv.DictReader(args.primary.open(encoding="utf-8")))
    plan = [(arm, optimizer, focal, reference)
            for arm, reference in (("fixed", "scramble"), ("tuned", "key"))
            for optimizer in ("cma", "de", "pso") for focal in ("block", "lex")]
    output = []
    pvalues = []
    for index, (arm, optimizer, focal, reference) in enumerate(plan):
        cells = defaultdict(list)
        for row in runs:
            if row[f"{arm}_role"] and row["optimizer"] == optimizer and \
                    row["encoding"] in (focal, reference):
                cells[(row["index"], row["encoding"])].append(row["best_value"])
        differences = []
        for source in range(12):
            a = sum(cells[(source, focal)]) / len(cells[(source, focal)])
            b = sum(cells[(source, reference)]) / len(cells[(source, reference)])
            differences.append(a - b)
        observed = abs(sum(differences) / 12)
        extreme = 0
        for signs in itertools.product((-1, 1), repeat=12):
            statistic = abs(sum(sign * value for sign, value in zip(signs, differences)) / 12)
            extreme += statistic >= observed - 1e-15
        pvalue = extreme / 4096
        pvalues.append(pvalue)
        output.append({"contrast_index": index, "arm": arm, "optimizer": optimizer,
                       "contrast": f"{focal}_minus_{reference}",
                       "independent_mean_difference": sum(differences) / 12,
                       "independent_extreme": extreme, "independent_p": pvalue})
    order = sorted(range(12), key=pvalues.__getitem__)
    adjusted = [0.0] * 12; running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (12 - rank) * pvalues[index]))
        adjusted[index] = running
    for row, reference, adjusted_value in zip(output, stored, adjusted):
        row["independent_holm_12"] = adjusted_value
        row["stored_mean_difference"] = reference["mean_difference"]
        row["stored_p"] = reference["exact_signflip_p"]
        row["stored_holm_12"] = reference["holm_adjusted_p_12"]
        row["all_match"] = (abs(row["independent_mean_difference"] - float(reference["mean_difference"])) <= 1e-15 and
                            row["independent_p"] == float(reference["exact_signflip_p"]) and
                            adjusted_value == float(reference["holm_adjusted_p_12"]))
    if not all(row["all_match"] for row in output):
        raise SystemExit("independent exact audit does not match primary table")
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader(); writer.writerows(output)
    print(json.dumps({"contrasts": 12, "all_match": True,
                      "raw_pvalues": pvalues, "holm_adjusted": adjusted}, indent=2))


if __name__ == "__main__":
    main()
