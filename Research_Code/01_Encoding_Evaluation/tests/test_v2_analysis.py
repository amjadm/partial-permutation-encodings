import unittest

import numpy as np

from analyze_v2 import bootstrap_mean_ci, exact_signflip_pvalue, holm_adjust


class V2StatisticalTests(unittest.TestCase):
    def test_exact_signflip_matches_manual_small_enumeration(self):
        values = np.array([1.0, 2.0, 4.0])
        observed = abs(values.mean())
        stats = []
        for mask in range(8):
            signs = np.array([1 if mask & (1 << i) else -1 for i in range(3)])
            stats.append(abs(np.mean(values * signs)))
        expected = np.mean(np.asarray(stats) >= observed - 1e-15)
        self.assertEqual(exact_signflip_pvalue(values), expected)

    def test_holm_known_values_and_monotonic_order(self):
        adjusted = holm_adjust([0.01, 0.04, 0.03, 0.20])
        np.testing.assert_allclose(adjusted, [0.04, 0.09, 0.09, 0.20])
        order = np.argsort([0.01, 0.04, 0.03, 0.20])
        self.assertTrue(np.all(np.diff(np.asarray(adjusted)[order]) >= 0))

    def test_bootstrap_is_deterministic_and_constant_is_exact(self):
        first = bootstrap_mean_ci(np.array([3.0, 3.0, 3.0]), 17, 100)
        second = bootstrap_mean_ci(np.array([3.0, 3.0, 3.0]), 17, 100)
        self.assertEqual(first, second)
        self.assertEqual(first, (3.0, 3.0))

    def test_invalid_statistical_inputs_rejected(self):
        with self.assertRaises(ValueError):
            exact_signflip_pvalue(np.array([]))
        with self.assertRaises(ValueError):
            holm_adjust([1.1])
        with self.assertRaises(ValueError):
            bootstrap_mean_ci(np.array([]), 1)


if __name__ == "__main__":
    unittest.main()
