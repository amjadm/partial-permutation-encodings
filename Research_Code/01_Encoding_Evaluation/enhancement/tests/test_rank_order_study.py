import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from enhancement.rank_order_study import (
    CANDIDATES,
    ENCODINGS,
    K,
    M,
    N,
    build_decoder,
    generate_path_instance,
    generate_scramble,
    initial_candidate,
    optimizer_rng,
    pso_parameters,
    run_continuous,
)
from enhancement.study_io import load_run_bundles, materialize_jsonl, write_run_bundle


def stable_result(result):
    ignored = {"wall_seconds", "decoder_seconds", "objective_seconds"}
    return {key: value for key, value in result.items() if key not in ignored}


class RankOrderStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Development-only namespace, disjoint from frozen training/evaluation.
        cls.stage, cls.index = 2, 999
        cls.scramble = generate_scramble(cls.stage, cls.index)
        cls.instance = generate_path_instance(cls.stage, cls.index, 999)

    def test_scramble_is_reproducible_bijection_with_inverse(self):
        other = generate_scramble(self.stage, self.index)
        self.assertTrue(np.array_equal(self.scramble, other))
        self.assertEqual(self.scramble.dtype, np.uint32)
        self.assertTrue(np.array_equal(np.sort(self.scramble),
                                       np.arange(M, dtype=np.uint32)))
        inverse = np.empty(M, dtype=np.uint32)
        inverse[self.scramble] = np.arange(M, dtype=np.uint32)
        self.assertTrue(np.array_equal(self.scramble[inverse],
                                       np.arange(M, dtype=np.uint32)))
        self.assertFalse(np.array_equal(self.scramble, generate_scramble(2, 998)))

    def test_all_normalized_integer_ranks_roundtrip_nearest_even(self):
        ranks = np.arange(M, dtype=np.int64)
        normalized = ranks.astype(float) / (M - 1)
        recovered = np.rint((M - 1) * normalized).astype(np.int64)
        self.assertTrue(np.array_equal(recovered, ranks))

    def test_every_encoding_preserves_common_initial_physical_tuple(self):
        initial = initial_candidate(self.stage, self.index, 2)
        for optimizer in ("cma", "de", "pso"):
            for configuration in range(5):
                for encoding in ENCODINGS:
                    rng = optimizer_rng(self.stage, self.index, 2, optimizer, encoding,
                                        configuration)
                    genotype, decode, _dimension = build_decoder(
                        encoding, initial, rng, self.scramble)
                    with self.subTest(optimizer=optimizer, configuration=configuration,
                                      encoding=encoding):
                        self.assertEqual(decode(genotype), initial)

    def test_random_stream_components_are_reproducible_and_distinct(self):
        a = optimizer_rng(0, 0, 0, "cma", "block", 0).random(8)
        b = optimizer_rng(0, 0, 0, "cma", "block", 0).random(8)
        c = optimizer_rng(0, 0, 0, "cma", "block", 1).random(8)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))
        self.assertNotEqual(initial_candidate(0, 0, 0), initial_candidate(0, 0, 1))

    def test_parameter_grids_and_pso_formula(self):
        self.assertEqual(CANDIDATES["cma"], (0.001, 0.01, 0.05, 0.15, 0.3))
        self.assertEqual(CANDIDATES["de"], (0.2, 0.4, 0.6, 0.8, 1.0))
        self.assertEqual(CANDIDATES["pso"], (4.05, 4.1, 4.2, 4.4, 5.0))
        chi, c1, c2 = pso_parameters(4.1)
        self.assertAlmostEqual(chi, 0.7298437881283576)
        self.assertEqual((c1, c2), (2.05, 2.05))

    def test_short_budget_accounting_and_configuration_overrides(self):
        initial = initial_candidate(self.stage, self.index, 0)
        for optimizer in ("cma", "de", "pso"):
            for encoding in ENCODINGS:
                result, trace = run_continuous(
                    optimizer, encoding, 2, self.instance, initial, 83, 0,
                    self.stage, self.index,
                    self.scramble)
                with self.subTest(optimizer=optimizer, encoding=encoding):
                    self.assertEqual(result["proposals"], 83)
                    self.assertEqual(result["valid_objective_calls"], 83)
                    self.assertEqual(result["invalid_decoder_proposals"], 0)
                    self.assertEqual(result["initial_decoded_physical_tuple"], initial)
                    self.assertEqual(result["parameters"]["configuration"], 2)
                    self.assertEqual([row["proposals"] for row in trace], [1])

    def test_identical_configuration_is_deterministically_reusable(self):
        initial = initial_candidate(self.stage, self.index, 1)
        first, _ = run_continuous(
            "de", "scramble", 3, self.instance, initial, 100, 1,
            self.stage, self.index,
            self.scramble)
        second, _ = run_continuous(
            "de", "scramble", 3, self.instance, initial, 100, 1,
            self.stage, self.index,
            self.scramble)
        self.assertEqual(stable_result(first), stable_result(second))

    def test_atomic_bundles_ignore_temporary_tail_and_require_full_trace(self):
        points = (1, 100)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            row = {"run_id": "r1", "failure_status": ""}
            trace = [{"run_id": "r1", "proposals": point} for point in points]
            write_run_bundle(root, "r1", row, trace)
            (root / "orphan.json.tmp").write_text('{"truncated":')
            self.assertEqual(set(load_run_bundles(root, points)), {"r1"})
            tasks = [{"run_id": "r1"}]
            runs, traces = root / "runs.jsonl", root / "traces.jsonl"
            materialize_jsonl(root, tasks, runs, traces, points)
            self.assertEqual(len(runs.read_text().splitlines()), 1)
            self.assertEqual(len(traces.read_text().splitlines()), 2)
            write_run_bundle(root, "bad", {"run_id": "bad", "failure_status": ""},
                             [{"run_id": "bad", "proposals": 1}])
            with self.assertRaises(SystemExit):
                load_run_bundles(root, points)


if __name__ == "__main__":
    unittest.main()
