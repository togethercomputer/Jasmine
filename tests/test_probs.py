import math
import unittest

from qdm.probs import confidence, expected_score, letter_distribution

LABELS = ["A", "B", "C"]


class ProbsTests(unittest.TestCase):
    def test_openai_style_full_coverage(self):
        lp = {"content": [{"token": "A", "logprob": math.log(0.7),
                           "top_logprobs": [{"token": "A", "logprob": math.log(0.7)},
                                            {"token": " B", "logprob": math.log(0.2)},
                                            {"token": "C", "logprob": math.log(0.1)}]}]}
        out = letter_distribution(lp, LABELS)
        self.assertAlmostEqual(out["probs"]["A"], 0.7, places=6)
        self.assertAlmostEqual(out["probs"]["B"], 0.2, places=6)
        self.assertAlmostEqual(out["coverage"], 1.0, places=6)
        self.assertEqual(out["floored"], [])

    def test_together_style_with_missing_letter_gets_floor(self):
        lp = {"tokens": ["A"], "token_logprobs": [math.log(0.8)],
              "top_logprobs": [{"A": math.log(0.8), "B": math.log(0.15), "the": math.log(0.05)}]}
        out = letter_distribution(lp, LABELS)
        self.assertEqual(out["floored"], ["C"])
        self.assertLess(out["probs"]["C"], out["probs"]["B"])
        self.assertAlmostEqual(sum(out["probs"].values()), 1.0, places=9)
        self.assertLess(out["coverage"], 1.0)

    def test_no_letters_raises(self):
        with self.assertRaises(ValueError):
            letter_distribution({"top_logprobs": [{"yes": -0.1}]}, LABELS)

    def test_expected_score_uses_values_then_positions(self):
        probs = {"A": 0.5, "B": 0.5}
        with_values = [{"label": "A", "key": "lo", "value": 1}, {"label": "B", "key": "hi", "value": 5}]
        self.assertAlmostEqual(expected_score(probs, with_values), 3.0)
        positional = [{"label": "A", "key": "lo"}, {"label": "B", "key": "hi"}]
        self.assertAlmostEqual(expected_score(probs, positional), 0.5)

    def test_confidence(self):
        self.assertEqual(confidence({"A": 0.2, "B": 0.7, "C": 0.1}), ("B", 0.7))


if __name__ == "__main__":
    unittest.main()
