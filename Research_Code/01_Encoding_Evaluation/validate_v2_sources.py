#!/usr/bin/env python3
"""Validate retained official TSPLIB inputs and write source metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

from encoding_eval.v2_benchmarks import SELECTED_TSPLIB, load_tsplib, validate_published_tour


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    records = []
    for instance_id, name in enumerate(SELECTED_TSPLIB):
        path = args.source_dir / f"{name}.tsp"
        instance = load_tsplib(path, instance_id)
        tour_path = args.source_dir / f"{name}.opt.tour"
        tour_length = (validate_published_tour(instance, tour_path.read_text())
                       if tour_path.exists() else None)
        records.append({
            "name": name, "list_index": instance_id, "dimension": instance.n + 1,
            "customer_count": instance.n, "type": "TSP", "edge_weight_type": "EUC_2D",
            "depot_node": 1, "published_optimum": instance.published_optimum,
            "official_tour_witness_retained": tour_path.exists(),
            "retained_tour_recomputed_length": tour_length,
            "tsp_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "tour_sha256": hashlib.sha256(tour_path.read_bytes()).hexdigest()
            if tour_path.exists() else None,
            "instance_url": ("https://comopt.ifi.uni-heidelberg.de/software/"
                             f"TSPLIB95/tsp/{name}.tsp.gz"),
        })
    payload = {
        "retrieval_date": str(date.today()),
        "official_archive_url": ("https://comopt.ifi.uni-heidelberg.de/software/"
                                 "TSPLIB95/tsp/ALL_tsp.tar.gz"),
        "official_optimum_table_url": ("https://comopt.ifi.uni-heidelberg.de/software/"
                                       "TSPLIB95/tsp/TSP-BEST.html"),
        "official_documentation_url": ("https://comopt.ifi.uni-heidelberg.de/software/"
                                       "TSPLIB95/tsp/tsp95.pdf"),
        "validation": ("Strict header/dimension checks; independent complete-matrix "
                       "EUC_2D construction; retained official tour length reproduction "
                       "where the official archive supplies a witness."),
        "instances": records,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"instances": len(records),
                      "tour_witnesses_validated": sum(r["official_tour_witness_retained"]
                                                      for r in records),
                      "missing_tour_witnesses": [r["name"] for r in records
                                                 if not r["official_tour_witness_retained"]]},
                     indent=2))


if __name__ == "__main__":
    main()
