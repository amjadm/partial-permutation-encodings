import unittest

import numpy as np

from analyze_enhancement_retained import (
    exact_signflip,
    holm_adjust,
    leave_one_out_means,
    paired_effect_summary,
    win_tie_loss,
)


class EnhancementRetainedAnalysisTests(unittest.TestCase):
    def test_win_tie_loss_direction_and_tolerance(self):
        self.assertEqual(win_tie_loss(np.array([0.2, 0.0, -0.3, 5e-13])),
                         (1, 2, 1))

    def test_leave_one_out_means(self):
        actual = leave_one_out_means(np.array([1.0, 2.0, 6.0]))
        np.testing.assert_allclose(actual, [4.0, 3.5, 1.5])

    def test_paired_summary_uses_sources_and_relative_reduction(self):
        scalar = np.array([4.0, 8.0, 5.0])
        key = np.array([2.0, 6.0, 6.0])
        result = paired_effect_summary(scalar - key, scalar, key)
        self.assertEqual(result["source_count"], 3)
        self.assertEqual((result["key_wins"], result["ties"],
                          result["scalar_wins"]), (2, 0, 1))
        self.assertAlmostEqual(result["mean_relative_objective_reduction"],
                               np.mean([0.5, 0.25, -0.2]))

    def test_exact_signflip_and_holm_independent_examples(self):
        extreme, total, pvalue = exact_signflip(np.array([1.0, 2.0, 4.0]))
        brute = []
        for bits in range(8):
            signed = [value if bits & (1 << i) else -value
                      for i, value in enumerate((1.0, 2.0, 4.0))]
            brute.append(abs(np.mean(signed)))
        expected = sum(value >= abs(np.mean([1.0, 2.0, 4.0])) - 1e-15
                       for value in brute) / 8
        self.assertEqual((extreme, total), (2, 8))
        self.assertEqual(pvalue, expected)
        self.assertEqual(holm_adjust([0.01, 0.04, 0.03, 0.20]),
                         [0.04, 0.09, 0.09, 0.20])


if __name__ == "__main__":
    unittest.main()
