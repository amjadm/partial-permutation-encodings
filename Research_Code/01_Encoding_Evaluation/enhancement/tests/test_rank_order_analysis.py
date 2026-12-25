import unittest

import numpy as np

from analyze_enhancement_rank_order import bootstrap_ci, exact_signflip, holm_adjust


class RankOrderAnalysisTests(unittest.TestCase):
    def test_exact_signflip_matches_manual_two_pair_enumeration(self):
        extreme, total, pvalue = exact_signflip(np.array([1.0, 2.0]))
        self.assertEqual((extreme, total), (2, 4))
        self.assertEqual(pvalue, 0.5)

    def test_holm_is_stepdown_monotone_in_sorted_order(self):
        adjusted = holm_adjust([0.01, 0.04, 0.03])
        self.assertEqual(adjusted, [0.03, 0.06, 0.06])

    def test_bootstrap_is_deterministic_and_constant_exact(self):
        self.assertEqual(bootstrap_ci([2.5] * 12, 7), (2.5, 2.5))
        self.assertEqual(bootstrap_ci([1, 2, 3], 9), bootstrap_ci([1, 2, 3], 9))

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            exact_signflip([])
        with self.assertRaises(ValueError):
            holm_adjust([1.1])
        with self.assertRaises(ValueError):
            bootstrap_ci([], 1)


if __name__ == "__main__":
    unittest.main()
