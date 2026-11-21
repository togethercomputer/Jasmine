import json
import unittest

from qdm.contract import ContractError, SYSTEM, messages, request_body, select, validate_record

GOOD = {
    "state": "Returns are allowed within 30 days. This purchase was 12 days ago.",
    "question": "Is this return within the allowed window?",
    "kind": "noul",
    "options": [
        {"label": "A", "key": "yes", "description": "Yes."},
        {"label": "B", "key": "no", "description": "No."},
        {"label": "C", "key": "unknown", "description": "Not enough information."},
    ],
    "answer": "A",
}


class ContractTests(unittest.TestCase):
    def test_valid_record_normalizes_answer_key(self):
        rec = validate_record(GOOD)
        self.assertEqual(rec["answer_key"], "yes")
        self.assertEqual(rec["kind"], "noul")

    def test_answer_key_alone_derives_label(self):
        rec = dict(GOOD)
        del rec["answer"]
        rec["answer_key"] = "no"
        self.assertEqual(validate_record(rec)["answer"], "B")

    def test_disagreeing_answer_and_key_rejected(self):
        rec = dict(GOOD, answer_key="no")
        with self.assertRaises(ContractError):
            validate_record(rec)

    def test_labels_must_be_consecutive(self):
        rec = json.loads(json.dumps(GOOD))
        rec["options"][2]["label"] = "D"
        with self.assertRaises(ContractError):
            validate_record(rec)

    def test_noul_requires_yes_and_no_keys(self):
        rec = json.loads(json.dumps(GOOD))
        rec["options"][1]["key"] = "nope"
        with self.assertRaises(ContractError):
            validate_record(rec)

    def test_score_values_must_ascend(self):
        rec = {"state": "s", "question": "q?", "kind": "score",
               "options": [{"label": "A", "key": "low", "description": "1", "value": 1},
                           {"label": "B", "key": "high", "description": "5", "value": 5},
                           {"label": "C", "key": "mid", "description": "3", "value": 3}]}
        with self.assertRaises(ContractError):
            validate_record(rec)

    def test_messages_match_tev1_rendering(self):
        msgs = messages(GOOD)
        self.assertEqual(msgs[0], {"role": "system", "content": SYSTEM})
        payload = json.loads(msgs[1]["content"])
        self.assertEqual(list(payload), ["state", "question", "options"])
        self.assertNotIn("kind", payload)
        self.assertEqual(list(payload["options"][0]), ["label", "key", "description"])
        self.assertEqual(msgs[2], {"role": "assistant", "content": "A"})

    def test_messages_without_answer_have_no_assistant_turn(self):
        rec = dict(GOOD)
        del rec["answer"]
        self.assertEqual(len(messages(rec)), 2)

    def test_request_body_vllm_dialect_spells_the_regex_differently_only(self):
        together = request_body(GOOD, "m")
        vllm = request_body(GOOD, "m", dialect="vllm")
        self.assertEqual(vllm["structured_outputs"], {"regex": together["response_format"]["pattern"]})
        self.assertNotIn("response_format", vllm)
        self.assertEqual({k: v for k, v in together.items() if k != "response_format"},
                         {k: v for k, v in vllm.items() if k != "structured_outputs"})
        with self.assertRaises(ContractError):
            request_body(GOOD, "m", dialect="openai")

    def test_request_body_defaults(self):
        body = request_body(GOOD, "together/Tev1-4B-experimental")
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["max_tokens"], 8)
        self.assertEqual(body["top_logprobs"], 3)
        self.assertEqual(body["response_format"]["pattern"], "(A|B|C)")
        self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(len(body["messages"]), 2, "the gold answer must never leak into a request")

    def test_select(self):
        self.assertEqual(select(" B", GOOD["options"]), {"label": "B", "key": "no"})
        with self.assertRaises(ContractError):
            select("AB", GOOD["options"])


if __name__ == "__main__":
    unittest.main()
