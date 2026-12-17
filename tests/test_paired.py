"""scripts/paired_jev.py: tev1 inputs -> our records, and paired scoring against Jev's saved answers."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdm.evaluate import read_records  # noqa: E402
from scripts.paired_jev import analyze, convert, mcnemar_exact, wilson  # noqa: E402

OPTS = [{"label": "A", "key": "phishing", "description": "Malicious."}, {"label": "B", "key": "legitimate", "description": "Safe."}]
ROUTE = [{"label": "A", "key": "billing", "description": "Billing."}, {"label": "B", "key": "sales", "description": "Sales."},
         {"label": "C", "key": "technical", "description": "Technical."}]


def item(suite, i, options, gold, **extra):
    return {"suite": suite, "id": f"{suite}:{i}", "gold": gold, **extra,
            "task": {"state": f"state {i}", "question": "Which?", "options": options}}


def jev_row(it, choice, probs):
    return {"id": it["id"], "suite": it["suite"], "ok": True, "status": 200, "prediction": choice, "correct": choice == it["gold"],
            "elapsed_ms": 100.0, "response": {"model": "typesafe/jev-test", "answers": {"decision": {"type": "choice", "choice": choice, "probabilities": probs}}}}


def our_row(it, pred_label, probs):
    by_label = {o["label"]: o["key"] for o in it["task"]["options"]}
    gold = next(o["label"] for o in it["task"]["options"] if o["key"] == it["gold"])
    return {"id": it["id"], "kind": "choice", "family": it["suite"], "labels": list(by_label), "gold": gold, "answer_key_by_label": by_label,
            "latency_ms": 50.0, "valid": True, "pred": pred_label, "probs": probs}


class PairedTest(unittest.TestCase):
    def setUp(self):
        self.items = [item("phishing", 0, OPTS, "phishing"), item("phishing", 1, OPTS, "legitimate"),
                      item("phishing", 2, OPTS, "phishing"), item("phishing", 3, OPTS, "legitimate"),
                      item("tool_risk", 0, OPTS, "phishing", difficulty="clear"), item("tool_risk", 1, OPTS, "legitimate", difficulty="ambiguous"),
                      item("ticket_routing", 0, ROUTE, "billing")]
        self.tmp = tempfile.TemporaryDirectory()
        self.bench = Path(self.tmp.name) / "bench"
        self.bench.mkdir()
        (self.bench / "inputs.json").write_text(json.dumps(self.items))
        jev = [jev_row(self.items[0], "phishing", {"phishing": 0.9, "legitimate": 0.1}),
               jev_row(self.items[1], "phishing", {"phishing": 0.6, "legitimate": 0.4}),   # Jev false positive
               jev_row(self.items[2], "phishing", {"phishing": 0.8, "legitimate": 0.2}),
               jev_row(self.items[3], "legitimate", {"phishing": 0.2, "legitimate": 0.8}),
               jev_row(self.items[4], "phishing", {"phishing": 0.7, "legitimate": 0.3}),
               jev_row(self.items[5], "phishing", {"phishing": 0.55, "legitimate": 0.45}),
               jev_row(self.items[6], "billing", {"billing": 1.0, "sales": 0.0, "technical": 0.0})]
        (self.bench / "jev.jsonl").write_text("\n".join(json.dumps(r) for r in jev) + "\n")
        ours = [our_row(self.items[0], "B", {"A": 0.3, "B": 0.7}),   # ours misses a phish
                our_row(self.items[1], "B", {"A": 0.1, "B": 0.9}),
                our_row(self.items[2], "A", {"A": 0.95, "B": 0.05}),
                our_row(self.items[3], "B", {"A": 0.05, "B": 0.95}),
                our_row(self.items[4], "A", {"A": 0.9, "B": 0.1}),
                our_row(self.items[5], "B", {"A": 0.4, "B": 0.6}),
                our_row(self.items[6], "A", {"A": 0.98, "B": 0.01, "C": 0.01})]
        self.results = Path(self.tmp.name) / "results.jsonl"
        self.results.write_text("\n".join(json.dumps(r) for r in ours) + "\n")
        (Path(self.tmp.name) / "temps.json").write_text(json.dumps({"temperatures": {"choice": 2.0}}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_convert_yields_valid_records_with_gold_labels(self):
        out = Path(self.tmp.name) / "records.jsonl"
        self.assertEqual(convert(self.bench / "inputs.json", out), 7)
        rows = read_records(out, None)
        self.assertEqual([r["family"] for r in rows][:2], ["phishing", "phishing"])
        self.assertEqual(rows[1]["answer"], "B")          # gold key legitimate -> label B
        self.assertEqual(rows[6]["answer_key"], "billing")

    def test_analyze_scores_both_sides_and_pairs_them(self):
        out = Path(self.tmp.name) / "paired"
        rep = analyze(self.results, self.bench, Path(self.tmp.name) / "temps.json", out, "unit")
        ph = rep["suites"]["phishing"]
        self.assertEqual((ph["ours"]["correct"], ph["jev"]["correct"]), (3, 3))
        self.assertEqual(ph["paired"], {"ours_only_correct": 1, "jev_only_correct": 1, "mcnemar_exact_p": 1.0})
        self.assertAlmostEqual(ph["ours"]["phishing_recall"], 0.5)
        self.assertAlmostEqual(ph["jev"]["false_positive_rate"], 0.5)
        self.assertIn("ece", ph["jev"])
        self.assertIn("ece", ph["ours_calibrated"])
        self.assertLess(ph["ours_calibrated"]["mean_confidence"], ph["ours"]["mean_confidence"])  # T=2 softens
        tr = rep["suites"]["tool_risk"]
        self.assertEqual(set(tr["by_difficulty"]), {"clear", "ambiguous"})
        self.assertEqual(tr["by_difficulty"]["ambiguous"]["ours"]["correct"], 1)
        self.assertEqual(rep["suites"]["ticket_routing"]["jev"]["accuracy"], 1.0)
        self.assertEqual(rep["attempts"]["ours"], {"attempts": 7, "failed": 0, "missing": 0})
        self.assertTrue((out / "README.md").read_text().startswith("# Paired comparison"))
        self.assertTrue((out / "report.json").exists())

    def test_statistics_helpers(self):
        lo, hi = wilson(50, 100)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertEqual(wilson(0, 0), [0.0, 0.0])
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertLess(mcnemar_exact(169, 415), 1e-20)
        self.assertEqual(mcnemar_exact(2, 2), 1.0)


if __name__ == "__main__":
    unittest.main()
