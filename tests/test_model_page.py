"""The Hugging Face model card and the sanitized run timeline it draws on."""
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.export_run import build_model_card  # noqa: E402
from scripts.run_timeline import load, summarize  # noqa: E402
from train.train_lora import log_event  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def ev(ts, event, pod, node="gpu-node-xyz12-abcde", **kw):
    return {"t": "2026-01-01T00:00:00Z", "ts": float(ts), "event": event, "pod": pod, "node": node, **kw}


EVENTS = [
    ev(0, "pod_start", "train-aaaaa", launch="1"), ev(250, "env_ready", "train-aaaaa", env="built", seconds=250),
    ev(400, "tokenized", "train-aaaaa", seconds=150.0, resume_from=None), ev(600, "first_step", "train-aaaaa", step=1, rss_gb=8.0),
    ev(650, "step", "train-aaaaa", step=50, rss_gb=8.1), ev(850, "checkpoint", "train-aaaaa", step=250),
    ev(900, "step", "train-aaaaa", step=300, rss_gb=8.6), ev(1000, "step", "train-aaaaa", step=400, rss_gb=8.8),
    ev(1100, "pod_start", "train-bbbbb", node="gpu-node-xyz12-fghij", launch="1"),
    ev(1120, "env_ready", "train-bbbbb", node="gpu-node-xyz12-fghij", env="reused", seconds=20),
    ev(1125, "incomplete_checkpoint", "train-bbbbb", node="gpu-node-xyz12-fghij", skipped=["checkpoint-500"]),
    ev(1280, "tokenized", "train-bbbbb", node="gpu-node-xyz12-fghij", seconds=150.0, resume_from="checkpoint-250"),
    ev(1400, "first_step", "train-bbbbb", node="gpu-node-xyz12-fghij", step=251, rss_gb=8.0),
    ev(2150, "train_end", "train-bbbbb", node="gpu-node-xyz12-fghij", step=1000),
    ev(2200, "done", "train-bbbbb", node="gpu-node-xyz12-fghij", merged=True),
]
CLUSTER = [{"t": "2026-01-01T00:16:00Z", "reason": "TogetherPreemptionNotified", "kind": "Node", "name": "gpu-node-xyz12-abcde"}]


class TimelineTest(unittest.TestCase):
    def test_summary_measures_restarts_and_names_no_cluster_resource(self):
        events = [dict(e, ts=e["ts"] + 1767225600) for e in EVENTS]  # 2026-01-01T00:00:00Z
        s = summarize(events, CLUSTER)
        first, second = s["pods"]
        self.assertEqual((first["pod"], first["node"], second["pod"], second["node"]), ("pod-1", "node-A", "pod-2", "node-B"))
        self.assertEqual((first["end"], second["end"]), ("node reclaimed", "completed"))
        self.assertEqual((first["startup_seconds"], second["startup_seconds"]), (600, 300))
        self.assertEqual((first["environment"], second["environment"]), ("built", "reused"))
        self.assertEqual(first["steps_redone_after"], 150)           # reached 400, next pod resumed from 250
        self.assertEqual(second["skipped_incomplete_checkpoints"], 1)
        t = s["totals"]
        self.assertEqual((t["pods"], t["nodes_used"], t["completed"], t["final_step"], t["steps_redone"]), (2, 2, True, 1000, 150))
        self.assertEqual(t["interruptions"], {"node reclaimed": 1})
        self.assertTrue(0 < t["productive_fraction"] < 1)
        text = json.dumps(s)
        self.assertIsNone(re.search(r"train-aaaaa|train-bbbbb|gpu-node|xyz12", text))

    def test_end_reasons_from_cluster_events_and_silence(self):
        base, node = 1767225600, "gpu-node-xyz12-abcde"
        def pod(name, t0, resume, steps):   # start, tokenized, then (offset, step) training events
            rows = [ev(t0, "pod_start", name), ev(t0 + 10, "tokenized", name, seconds=5.0, resume_from=resume)]
            rows += [ev(t0 + off, "first_step" if j == 0 else "step", name, step=step) for j, (off, step) in enumerate(steps)]
            return rows
        events = (pod("a", 0, None, [(20, 1), (100, 400)])                       # silent from 100 until b starts at 1000
                  + pod("b", 1000, "checkpoint-250", [(20, 251), (100, 900)])    # kernel OOM kill on its node at 1130
                  + pod("c", 1200, "checkpoint-1000", [])                         # deleted before it trained
                  + pod("d", 1300, "checkpoint-1000", [])                         # died on its own before training
                  + pod("e", 1400, "checkpoint-750", [(20, 751), (100, 1000)]) + [ev(1510, "done", "e")])
        cluster = [{"t": "2026-01-01T00:18:50Z", "kind": "Node", "reason": "OOMKilling", "name": node},
                   {"t": "2026-01-01T00:20:30Z", "kind": "Pod", "reason": "Killing", "name": "c"}]
        s = summarize([dict(e, ts=e["ts"] + base) for e in events], cluster)
        self.assertEqual([p["end"] for p in s["pods"]], ["stalled", "out of memory", "pod deleted", "failed before training", "completed"])
        self.assertEqual(s["pods"][0]["steps_redone_after"], 150)
        self.assertEqual(s["pods"][1]["steps_redone_after"], 150)   # measured against pod e, the next pod that trained
        self.assertEqual(s["totals"]["steps_redone"], 300)

    def test_load_reads_cluster_events_beside_the_run_or_at_the_volume_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "runs" / "r1"
            run.mkdir(parents=True)
            self.assertIsNone(load(run))
            (run / "events.jsonl").write_text("\n".join(json.dumps(dict(e, ts=e["ts"] + 1767225600)) for e in EVENTS))
            self.assertEqual(load(run)["pods"][0]["end"], "interrupted")
            (Path(tmp) / "cluster-events.jsonl").write_text(json.dumps(CLUSTER[0]))
            self.assertEqual(load(run)["pods"][0]["end"], "node reclaimed")

    def test_watchdog_event_is_written_from_any_rank(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"RANK": "5"}):
            log_event(tmp, "step", step=1)
            log_event(tmp, "watchdog", any_rank=True, step=10, idle_seconds=601)
            rows = [json.loads(l) for l in (Path(tmp) / "events.jsonl").read_text().splitlines()]
            self.assertEqual([r["event"] for r in rows], ["watchdog"])


class ModelCardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name) / "runs" / "r1"
        self.run.mkdir(parents=True)
        (self.run / "run.json").write_text((ROOT / "runs" / "qdm-4b-v0" / "run.json").read_text())

    def tearDown(self):
        self.tmp.cleanup()

    def test_card_reports_measured_numbers_and_valid_front_matter(self):
        events = [dict(e, ts=e["ts"] + 1767225600) for e in EVENTS]
        card = build_model_card("some-org/Jasmine-1-4B", self.run, ROOT / "outputs" / "qdm-4b-v0", summarize(events, CLUSTER))
        front = card.split("---")[1]
        self.assertIn("base_model: Qwen/Qwen3.5-4B", front)
        self.assertIn("license: apache-2.0", front)
        self.assertIn("# Jasmine-1-4B", card)
        self.assertIn('repo = "some-org/Jasmine-1-4B"', card)
        report = json.loads((ROOT / "outputs" / "qdm-4b-v0" / "report.json").read_text())
        self.assertIn(f"**{report['calibrated']['accuracy']:.3f}**", card)       # numbers come from the report, not prose
        self.assertIn("| **all** | 4,360 |", card)
        self.assertIn("## Calibration", card)
        self.assertIn("1 × node reclaimed", card)
        self.assertIsNone(re.search(r"gpu-node|train-aaaaa", card))

    def test_card_without_eval_or_timeline_omits_those_sections(self):
        card = build_model_card("o/n", self.run, None, None)
        self.assertNotIn("## Evaluation", card)
        self.assertNotIn("## Calibration", card)
        self.assertIn("## How to use", card)
        self.assertIn("interrupted pods resume automatically", card)

    def test_usage_example_in_card_is_valid_python(self):
        card = build_model_card("o/n", self.run, None, None)
        code = card.split("```python\n")[1].split("```")[0]
        compile(code, "<card>", "exec")


if __name__ == "__main__":
    unittest.main()
