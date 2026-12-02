from __future__ import annotations

import math
import unittest

from papg.calibration import (
    BinnedUpperBounds,
    betainc,
    beta_ppf,
    clopper_pearson_upper,
    conformal_warning_threshold,
)


class BetaTest(unittest.TestCase):
    def test_uniform_beta_is_identity(self) -> None:
        for x in (0.1, 0.5, 0.9):
            self.assertAlmostEqual(betainc(1.0, 1.0, x), x, places=6)

    def test_ppf_roundtrip(self) -> None:
        q = 0.95
        x = beta_ppf(q, 2.0, 5.0)
        self.assertAlmostEqual(betainc(2.0, 5.0, x), q, places=6)

    def test_clopper_pearson_bounds(self) -> None:
        self.assertEqual(clopper_pearson_upper(5, 5, 0.05), 1.0)
        self.assertEqual(clopper_pearson_upper(0, 0, 0.05), 1.0)
        low = clopper_pearson_upper(0, 50, 0.05)
        high = clopper_pearson_upper(10, 50, 0.05)
        self.assertLess(low, high)
        self.assertLess(10 / 50, high)


class BinningTest(unittest.TestCase):
    def test_upper_bounds_dominate_empirical_rates(self) -> None:
        scores = [i / 200 for i in range(200)]
        labels = [1 if s > 0.7 else 0 for s in scores]
        bounds = BinnedUpperBounds(num_bins=10, delta=0.05, min_bin_size=20).fit(scores, labels)
        self.assertGreaterEqual(bounds.bin_count, 1)
        for b in range(bounds.bin_count):
            empirical = bounds.positives[b] / max(1, bounds.counts[b])
            self.assertGreaterEqual(bounds.upper[b], empirical)
            self.assertTrue(0.0 <= bounds.upper[b] <= 1.0)
        self.assertGreater(bounds.upper_for(0.99), bounds.upper_for(0.1))

    def test_small_bins_are_pooled(self) -> None:
        scores = [i / 30 for i in range(30)]
        labels = [0] * 30
        bounds = BinnedUpperBounds(num_bins=10, delta=0.05, min_bin_size=20).fit(scores, labels)
        self.assertLessEqual(bounds.bin_count, 2)
        self.assertEqual(sum(bounds.counts), 30)


class ConformalTest(unittest.TestCase):
    def test_threshold_satisfies_risk_bound(self) -> None:
        case_scores = [[0.9, 0.8, 0.7] for _ in range(20)]
        first_attempt = [3] * 20
        theta = conformal_warning_threshold(case_scores, first_attempt, alpha=0.1, ell=1)
        self.assertGreaterEqual(theta, 0.9)

    def test_late_cases_dominate(self) -> None:
        case_scores = [[0.01, 0.02], [0.01, 0.02]] + [[0.9, 0.8] for _ in range(18)]
        first_attempt = [3] * 20
        theta = conformal_warning_threshold(case_scores, first_attempt, alpha=0.1, ell=1)
        self.assertLessEqual(theta, 0.9)

    def test_alpha_too_small_raises(self) -> None:
        with self.assertRaises(ValueError):
            conformal_warning_threshold([[0.5]], [3], alpha=0.01, ell=1)


if __name__ == "__main__":
    unittest.main()
