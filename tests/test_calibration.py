import math
import random
import unittest

from qdm.calibration import apply_temperature, brier, ece, fit_temperature, nll, reliability

LABELS = ["A", "B"]


def synthetic(n=2000, true_t=2.5, seed=0):
    """Rows whose probs are overconfident by factor true_t relative to the data-generating process."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        z = rng.uniform(-3, 3)
        p_true = 1 / (1 + math.exp(-z))
        gold = "A" if rng.random() < p_true else "B"
        p_over = 1 / (1 + math.exp(-z * true_t))
        rows.append({"labels": LABELS, "gold": gold, "probs": {"A": p_over, "B": 1 - p_over}})
    return rows


class CalibrationTests(unittest.TestCase):
    def test_apply_temperature_identity_and_softening(self):
        p = {"A": 0.9, "B": 0.1}
        same = apply_temperature(p, LABELS, 1.0)
        self.assertAlmostEqual(same["A"], 0.9, places=9)
        soft = apply_temperature(p, LABELS, 3.0)
        self.assertLess(soft["A"], 0.9)
        self.assertAlmostEqual(sum(soft.values()), 1.0, places=9)

    def test_fit_recovers_overconfidence_factor(self):
        rows = synthetic()
        t = fit_temperature(rows)
        self.assertGreater(t, 1.8)
        self.assertLess(t, 3.4)
        calibrated = [{**r, "probs": apply_temperature(r["probs"], LABELS, t)} for r in rows]
        self.assertLess(ece(calibrated), ece(rows))

    def test_fit_on_empty_returns_one(self):
        self.assertEqual(fit_temperature([]), 1.0)

    def test_brier_and_nll_bounds(self):
        self.assertAlmostEqual(brier({"A": 1.0, "B": 0.0}, LABELS, "A"), 0.0)
        self.assertAlmostEqual(brier({"A": 0.0, "B": 1.0}, LABELS, "A"), 2.0)
        self.assertAlmostEqual(nll({"A": 0.5, "B": 0.5}, LABELS, "A"), math.log(2))

    def test_reliability_bins_and_ece_of_perfect_calibration(self):
        rows = [{"labels": LABELS, "gold": "A" if i % 10 < 7 else "B", "probs": {"A": 0.7, "B": 0.3}} for i in range(100)]
        table = reliability(rows, bins=10)
        self.assertEqual(len(table), 1)
        self.assertEqual(table[0]["n"], 100)
        self.assertAlmostEqual(ece(rows), 0.0, places=9)


if __name__ == "__main__":
    unittest.main()
