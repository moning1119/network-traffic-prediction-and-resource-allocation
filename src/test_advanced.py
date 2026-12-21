"""Unit tests for equal-budget allocation, causality, and burst injection."""
import unittest

import numpy as np

from advanced_experiment import allocate_online, calibrate_offset, features, inject_bursts


class AdvancedExperimentTests(unittest.TestCase):
    def test_exact_budget_and_bounds(self):
        forecast = np.array([0, 10, 100, 50, 1, 40], dtype=float)
        for budget in (0, 20, 50, 60):
            capacity, _ = allocate_online(forecast, 0, budget, 60, horizon=3)
            self.assertAlmostEqual(capacity.sum(), budget * len(forecast))
            self.assertTrue(np.all(capacity >= 0))
            self.assertTrue(np.all(capacity <= 60))

    def test_causal_budget_allocation(self):
        a = np.array([10, 20, 30, 40, 50, 60], dtype=float)
        b = np.array([10, 20, 30, 80, 90, 0], dtype=float)
        ca, _ = allocate_online(a, 0, 40, 100)
        cb, _ = allocate_online(b, 0, 40, 100)
        np.testing.assert_allclose(ca[:3], cb[:3])

    def test_validation_calibration(self):
        forecast = np.array([0, 10, 30, 80, 120], dtype=float)
        for budget in (10, 50, 90):
            offset = calibrate_offset(forecast, budget, 100)
            self.assertAlmostEqual(np.clip(forecast + offset, 0, 100).mean(), budget)

    def test_feature_causality(self):
        a = np.arange(700, dtype=float)
        b = a.copy()
        b[400:] += 800
        fa, fb = features(a), features(b)
        cols = [c for c in fa.columns if c != "traffic"]
        np.testing.assert_allclose(fa.loc[fa.step <= 400, cols], fb.loc[fb.step <= 400, cols])

    def test_burst_only_in_test(self):
        traffic = np.ones(100, dtype=float)
        stress, mask, onset = inject_bursts(traffic, 50, [10, 25], 5.0)
        np.testing.assert_allclose(stress[:50], traffic[:50])
        self.assertEqual(mask.sum(), 12)
        self.assertEqual(onset.sum(), 2)
        self.assertEqual(stress[60], 6.0)
        self.assertEqual(stress[66], 1.0)


if __name__ == "__main__":
    unittest.main()
