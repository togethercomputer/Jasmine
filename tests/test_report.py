import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from qdm.report import load, summarize, fit_per_kind, main


def row(i, gold, pa, kind="choice", group=None, keys=None):
    r = {"id": str(i), "kind": kind, "labels": ["A", "B"], "gold": gold, "probs": {"A": pa, "B": 1 - pa}}
    if group:
        r["permutation_group"] = group
        r["answer_key_by_label"] = keys
    return r


class ReportTests(unittest.TestCase):
    def test_summary_and_permutation_consistency(self):
        rows = [row(1, "A", 0.9, group="g1", keys={"A": "yes", "B": "no"}),
                row(2, "B", 0.2, group="g1", keys={"A": "no", "B": "yes"}),   # same decision reordered, consistent
                row(3, "A", 0.6, group="g2", keys={"A": "x", "B": "y"}),
                row(4, "A", 0.6, group="g2", keys={"A": "y", "B": "x"}),      # inconsistent
                row(5, "B", 0.8)]                                             # wrong
        s = summarize(rows)
        self.assertEqual(s["n"], 5)
        self.assertAlmostEqual(s["accuracy"], 0.8)
        self.assertEqual(s["permutation_consistency"]["groups"], 2)
        self.assertAlmostEqual(s["permutation_consistency"]["consistent_rate"], 0.5)

    def test_cli_with_calibration(self):
        with tempfile.TemporaryDirectory() as d:
            dev = Path(d) / "dev.jsonl"
            test = Path(d) / "test.jsonl"
            rows = [row(i, "A" if i % 2 else "B", 0.95 if i % 2 else 0.05) for i in range(40)]
            rows += [row(100 + i, "B", 0.95) for i in range(10)]  # overconfident mistakes
            dev.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            test.write_text("\n".join(json.dumps(r) for r in rows[:20]) + "\n")
            temps = fit_per_kind(load(dev))
            self.assertGreater(temps["choice"], 1.0)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main([str(test), "--calibrate", str(dev)]), 0)
            report = json.loads(out.getvalue())
            self.assertLess(report["calibrated"]["mean_confidence"], report["raw"]["mean_confidence"])


if __name__ == "__main__":
    unittest.main()
