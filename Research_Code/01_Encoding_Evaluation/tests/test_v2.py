import unittest
from pathlib import Path

import numpy as np

from encoding_eval import ObjectRelabeling
from encoding_eval.experiments import generate_instance
from encoding_eval.v2_benchmarks import (
    SELECTED_TSPLIB,
    euc_2d_distance,
    load_tsplib,
    parse_tsplib_text,
    validate_published_tour,
)
from encoding_eval.v2_optimizers import (
    _apply_move,
    _decoder,
    reflect_unit,
    run_brkga,
    run_cma_v2,
    run_de,
    run_ils,
    run_pso,
)


class V2OptimizerTests(unittest.TestCase):
    def setUp(self):
        self.instance = generate_instance("path", 8, 990)
        self.relabeling = ObjectRelabeling(tuple(range(8)))
        self.initial = (0, 3, 5, 7)
        self.trace_points = (1, 17, 83)

    def _check(self, runner, expected_method):
        result, trace = runner()
        self.assertEqual(result["method"], expected_method)
        self.assertEqual(result["proposals"], 83)
        self.assertEqual(result["proposal_budget"], 83)
        self.assertEqual(result["valid_objective_calls"] +
                         result["invalid_decoder_proposals"], 83)
        self.assertEqual(result["initial_decoded_physical_tuple"], self.initial)
        self.assertFalse(result["initial_decode_changed"])
        self.assertEqual(len(result["best_physical_tuple"]), 4)
        self.assertEqual(len(set(result["best_physical_tuple"])), 4)
        self.assertAlmostEqual(
            result["best_value"], self.instance.objective(result["best_physical_tuple"]),
            places=15)
        self.assertEqual([row["proposals"] for row in trace], list(self.trace_points))
        self.assertTrue(all(trace[i]["best_value"] >= trace[i + 1]["best_value"]
                            for i in range(len(trace) - 1)))
        self.assertTrue(all(row["best_physical_tuple"] is not None for row in trace))
        self.assertTrue(all(row["valid_objective_calls"] +
                            row["invalid_decoder_proposals"] == row["proposals"]
                            for row in trace))

    def test_de_crossed_with_all_encodings_exact_budget(self):
        for encoding in ("block", "lex", "key"):
            with self.subTest(encoding=encoding):
                self._check(
                    lambda encoding=encoding: run_de(
                        encoding, self.instance, 4, self.relabeling, self.initial,
                        83, 2, 0, self.trace_points, population_size=10),
                    f"{encoding}_de")

    def test_pso_crossed_with_all_encodings_exact_budget(self):
        for encoding in ("block", "lex", "key"):
            with self.subTest(encoding=encoding):
                self._check(
                    lambda encoding=encoding: run_pso(
                        encoding, self.instance, 4, self.relabeling, self.initial,
                        83, 2, 0, self.trace_points, swarm_size=10),
                    f"{encoding}_pso")

    def test_cma_v2_crossed_with_all_encodings_exact_budget(self):
        for encoding in ("block", "lex", "key"):
            with self.subTest(encoding=encoding):
                self._check(
                    lambda encoding=encoding: run_cma_v2(
                        encoding, self.instance, 4, self.relabeling, self.initial,
                        83, 2, 0, self.trace_points, sigma0=0.05,
                        population_size=10),
                    f"{encoding}_cma")

    def test_brkga_and_ils_exact_budget(self):
        self._check(lambda: run_brkga(
            self.instance, 4, self.relabeling, self.initial, 83, 2, 0,
            self.trace_points, population_size=20), "brkga")
        self._check(lambda: run_ils(
            self.instance, 4, self.relabeling, self.initial, 83, 2, 0,
            self.trace_points, perturbation_strength=2), "ils")

    def test_de_is_deterministic_apart_from_timing(self):
        args = ("key", self.instance, 4, self.relabeling, self.initial,
                83, 5, 0, self.trace_points)
        first, first_trace = run_de(*args, population_size=10)
        second, second_trace = run_de(*args, population_size=10)
        ignored = {"wall_seconds", "decoder_seconds", "objective_seconds"}
        self.assertEqual({k: v for k, v in first.items() if k not in ignored},
                         {k: v for k, v in second.items() if k not in ignored})
        for a, b in zip(first_trace, second_trace):
            self.assertEqual({k: v for k, v in a.items() if not k.endswith("seconds")},
                             {k: v for k, v in b.items() if not k.endswith("seconds")})

    def test_short_run_is_exact_prefix_of_long_run_for_all_methods(self):
        runners = []
        for encoding in ("block", "lex", "key"):
            runners.append(lambda budget, encoding=encoding: run_cma_v2(
                encoding, self.instance, 4, self.relabeling, self.initial,
                budget, 8, 0, (83,), sigma0=0.05, population_size=10))
            runners.append(lambda budget, encoding=encoding: run_de(
                encoding, self.instance, 4, self.relabeling, self.initial,
                budget, 8, 0, (83,), population_size=10))
            runners.append(lambda budget, encoding=encoding: run_pso(
                encoding, self.instance, 4, self.relabeling, self.initial,
                budget, 8, 0, (83,), swarm_size=10))
        runners.extend((
            lambda budget: run_brkga(self.instance, 4, self.relabeling, self.initial,
                                     budget, 8, 0, (83,), population_size=20),
            lambda budget: run_ils(self.instance, 4, self.relabeling, self.initial,
                                   budget, 8, 0, (83,), perturbation_strength=2),
        ))
        compared = ("best_value", "best_physical_tuple", "valid_objective_calls",
                    "invalid_decoder_proposals", "unique_tuples", "unique_subsets",
                    "duplicate_tuple_proposals", "duplicate_subset_proposals",
                    "boundary_repaired_proposals")
        for index, runner in enumerate(runners):
            with self.subTest(method_index=index):
                _short_result, short_trace = runner(83)
                _long_result, long_trace = runner(163)
                self.assertEqual(len(short_trace), 1)
                self.assertEqual(len(long_trace), 1)
                for field in compared:
                    self.assertEqual(short_trace[0][field], long_trace[0][field])
                if index in (0, 3, 6):
                    self.assertEqual(_short_result["unscored_optimizer_draws"], 8)

    def test_reflection_and_all_ils_moves_are_feasible(self):
        reflected = reflect_unit(np.array([-4.2, -1.2, -0.2, 0.2, 1.2, 2.2, 5.2]))
        np.testing.assert_allclose(reflected, [0.2, 0.8, 0.2, 0.2, 0.8, 0.2, 0.8])
        candidate = (0, 2, 4, 6)
        for move in (("swap", 0, 3), ("insert", 0, 2),
                     ("reverse", 1, 3), ("replace", 2, 7)):
            proposal = _apply_move(candidate, move, 8)
            self.assertEqual(len(proposal), len(set(proposal)))
            self.assertTrue(all(0 <= item < 8 for item in proposal))

    def test_scalar_endpoint_error_is_exposed(self):
        n = k = 20
        descending = tuple(reversed(range(n)))
        _initial, decode, _dimension = _decoder(
            "lex", n, k, descending, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            decode(np.array([1.0]))


class TSPLIBParserTests(unittest.TestCase):
    def test_half_up_distance_and_small_hand_computation(self):
        self.assertEqual(euc_2d_distance((0.0, 0.0), (1.5, 0.0)), 2)
        text = """NAME: eil51
TYPE: TSP
DIMENSION: 3
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION
1 0 0
2 3 4
3 0 4
EOF
"""
        instance = parse_tsplib_text(text, 99)
        self.assertEqual(instance.edge_values, ((0, 5, 4), (5, 0, 3), (4, 3, 0)))
        self.assertEqual(instance.max_edge, 5)
        self.assertEqual(instance.raw_length((0, 1)), 12)
        self.assertEqual(instance.objective((0, 1)), 0.8)

    def test_all_retained_headers_and_available_optimal_tours(self):
        root = (Path(__file__).resolve().parents[3] /
                "Research_Articles/01_Encoding_Evaluation/v2/sources/tsplib_raw")
        validated = []
        for instance_id, name in enumerate(SELECTED_TSPLIB):
            instance = load_tsplib(root / f"{name}.tsp", instance_id)
            self.assertEqual(instance.name, name)
            self.assertEqual(instance.n + 1, int(name[-3:]) if name[-3:].isdigit()
                             else int(name[-2:]))
            self.assertEqual(instance.max_edge,
                             max(max(row) for row in instance.edge_values))
            tour_path = root / f"{name}.opt.tour"
            if tour_path.exists():
                self.assertEqual(validate_published_tour(instance, tour_path.read_text()),
                                 instance.published_optimum)
                validated.append(name)
        self.assertEqual(set(validated), set(SELECTED_TSPLIB) - {"rat99", "pr107"})


if __name__ == "__main__":
    unittest.main()
