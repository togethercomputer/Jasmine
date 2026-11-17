"""Endpoint path tested against a fake OpenAI-compatible server (standard library only)."""
import json
import math
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from qdm.client import decide
from qdm.evaluate import run_endpoint, result_row
from qdm.report import summarize

RECORD = {"kind": "noul", "state": "Returns within 30 days. Bought 12 days ago.", "question": "Within window?",
          "options": [{"label": "A", "key": "yes", "description": "Yes."}, {"label": "B", "key": "no", "description": "No."}],
          "answer_key": "yes", "id": "t:1", "family": "policy_routing", "label_tier": "rule"}


class Handler(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.seen.append(body)
        resp = {"choices": [{"message": {"role": "assistant", "content": "A"},
                             "logprobs": {"content": [{"token": "A", "logprob": math.log(0.75),
                                                       "top_logprobs": [{"token": "A", "logprob": math.log(0.75)},
                                                                        {"token": "B", "logprob": math.log(0.25)}]}]}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 1}}
        data = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_decide_returns_distribution_and_sends_contract(self):
        out = decide(RECORD, "m", self.base, temperatures={"noul": 2.0})
        self.assertEqual(out["key"], "yes")
        self.assertAlmostEqual(out["coverage"], 1.0)
        self.assertLess(out["probs"]["A"], 0.75, "temperature 2 softens the raw 0.75")
        sent = Handler.seen[-1]
        self.assertEqual(sent["max_tokens"], 8)
        self.assertEqual(sent["response_format"]["pattern"], "(A|B)")
        self.assertNotIn("answer", sent["messages"][1]["content"])

    def test_run_endpoint_rows_feed_report(self):
        rows = run_endpoint([dict(RECORD, answer="A")], "m", self.base, concurrency=2)
        self.assertTrue(rows[0]["valid"])
        s = summarize(rows)
        self.assertEqual(s["accuracy"], 1.0)

    def test_failed_request_is_recorded_not_raised(self):
        rows = run_endpoint([dict(RECORD, answer="A")], "m", "http://127.0.0.1:1/v1", concurrency=1)
        self.assertFalse(rows[0]["valid"])
        self.assertIn("error", rows[0])


if __name__ == "__main__":
    unittest.main()
