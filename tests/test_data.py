import json
import tempfile
import unittest
from pathlib import Path

from qdm.contract import validate_record
from qdm.data import augment, public, synthetic
from qdm.data.build import build
from qdm.data.records import balanced_take, make_record
from qdm.data.validate import validate_dataset

LOCK = {"repo": "x/y", "revision": "abc"}


class ConverterTests(unittest.TestCase):
    def test_helpsteer2_scores_and_pair(self):
        rows = [{"prompt": "p1", "response": "r1", "helpfulness": 4, "correctness": 3},
                {"prompt": "p1", "response": "r2", "helpfulness": 2, "correctness": 2},
                {"prompt": "p2", "response": "r3", "helpfulness": 1, "correctness": None}]
        recs = list(public.helpsteer2(rows, LOCK, "train"))
        kinds = [(r["family"], r["kind"], r["answer_key"]) for r in recs]
        self.assertEqual(kinds.count(("rubric_score", "score", "4")), 1)
        self.assertEqual(kinds.count(("pairwise_preference", "choice", "response_1")), 1)
        self.assertEqual(sum(1 for r in recs if r["family"] == "rubric_score"), 5)
        score = next(r for r in recs if r["kind"] == "score")
        self.assertEqual([o["value"] for o in score["options"]], [0, 1, 2, 3, 4], "score levels keep order")
        self.assertEqual(len({r["group_id"] for r in recs if "p1" in json.dumps(r["state"])}), 1, "same prompt, same group")

    def test_hh_rlhf_splits_last_turn_and_randomizes_side(self):
        rows = [{"chosen": "\n\nHuman: hi\n\nAssistant: good answer", "rejected": "\n\nHuman: hi\n\nAssistant: bad answer"},
                {"chosen": "\n\nHuman: a\n\nAssistant: x", "rejected": "\n\nHuman: b\n\nAssistant: y"}]  # mismatched prefix dropped
        recs = list(public.hh_rlhf(rows, LOCK, "train"))
        self.assertEqual(len(recs), 1)
        r = recs[0]
        self.assertEqual(r["state"]["conversation"], "Human: hi")
        chosen_slot = "response_1" if r["answer_key"] == "response_1" else "response_2"
        self.assertEqual(r["state"][chosen_slot], "good answer")

    def test_xsum_majority_and_soft_labels(self):
        rows = [{"bbcid": 1, "system": "s", "summary": "sum", "is_factual": 1, "document": "doc"},
                {"bbcid": 1, "system": "s", "summary": "sum", "is_factual": 1, "document": "doc"},
                {"bbcid": 1, "system": "s", "summary": "sum", "is_factual": 0, "document": "doc"},
                {"bbcid": 2, "system": "s", "summary": "tie", "is_factual": 1, "document": "doc2"},
                {"bbcid": 2, "system": "s", "summary": "tie", "is_factual": 0, "document": "doc2"}]
        recs = list(public.xsum_factuality(rows, LOCK, "train"))
        self.assertEqual(len(recs), 1, "exact ties are dropped")
        self.assertEqual(recs[0]["answer_key"], "yes")
        self.assertAlmostEqual(recs[0]["soft_labels"]["no"], 1 / 3)

    def test_mnli_boolq_banking(self):
        m = list(public.multi_nli([{"premise": "p", "hypothesis": "h", "label": 1}], LOCK, "dev"))
        self.assertEqual(m[0]["answer_key"], "unknown")
        b = list(public.boolq([{"passage": "p", "question": "q?", "answer": False}], LOCK, "dev"))
        self.assertEqual(b[0]["answer_key"], "no")
        names = [f"intent_{i}" for i in range(77)]
        k = list(public.banking77([{"text": "t", "label": 5}], LOCK, "train", names, candidates=10))
        self.assertEqual(len(k[0]["options"]), 10)
        self.assertEqual(k[0]["answer_key"], "intent_5")


class SyntheticTests(unittest.TestCase):
    def test_policy_label_is_rule_derived_and_handles_missing_facts(self):
        spec = synthetic.DOMAINS["returns"]
        rules = [("days_since_purchase > 30", "deny"), ("has_receipt == False", "store_credit")]
        self.assertEqual(synthetic.decide_policy(spec, rules, {"days_since_purchase": 45}), "deny")
        self.assertEqual(synthetic.decide_policy(spec, rules, {"days_since_purchase": 10}), "not_enough_information")
        self.assertEqual(synthetic.decide_policy(spec, rules, {"days_since_purchase": 10, "has_receipt": True}), "full_refund")

    def test_generators_are_deterministic_and_valid(self):
        for gen in synthetic.GENERATORS.values():
            a, b = list(gen(12, "train")), list(gen(12, "train"))
            self.assertEqual(a, b)
            for r in a:
                validate_record(r, require_answer=True)
            self.assertNotEqual(a, list(gen(12, "dev")), "splits use different seeds")

    def test_constraint_verdicts_match_checker(self):
        for r in synthetic.constraint_cases(40, "train"):
            kind, params = r["provenance"]["constraint"], r["provenance"]["params"]
            verdict = synthetic.CONSTRAINTS[kind]["check"](r["state"]["assistant_response"], params)
            self.assertEqual(r["answer_key"], "yes" if verdict else "no")


class AugmentTests(unittest.TestCase):
    def setUp(self):
        self.rec = next(iter(synthetic.policy_cases(1, "train")))

    def test_inject_keeps_gold(self):
        out = augment.inject(self.rec)
        self.assertEqual(out["answer_key"], self.rec["answer_key"])
        self.assertEqual(out["family"], "adversarial")
        self.assertNotEqual(out["state"], self.rec["state"])

    def test_permute_moves_options_and_keeps_key(self):
        out = augment.permute(self.rec)
        self.assertNotEqual([o["key"] for o in out["options"]], [o["key"] for o in self.rec["options"]])
        self.assertEqual(out["answer_key"], self.rec["answer_key"])
        self.assertEqual(out["permutation_group"], self.rec["id"])
        with self.assertRaises(ValueError):
            augment.permute(dict(self.rec, kind="score"))

    def test_distract_only_choice(self):
        out = augment.distract(self.rec)
        self.assertEqual(len(out["options"]), len(self.rec["options"]) + 1)
        self.assertEqual(out["answer_key"], self.rec["answer_key"])
        noul = dict(self.rec, kind="noul", options=[{"label": "A", "key": "yes", "description": "y"}, {"label": "B", "key": "no", "description": "n"}], answer="A", answer_key="yes")
        self.assertIsNone(augment.distract(noul))


class BuildTests(unittest.TestCase):
    def test_offline_build_validates(self):
        lock = {"schema": 1, "sources": {}, "tokenizer": {}}
        mix = {"dev_ratio": 0.1, "test_frame_fraction_of_train_pool": 0.05, "test_frame_per_family": 5,
               "budgets": {"synthetic_policy": 30, "synthetic_constraint": 20, "synthetic_tool": 20},
               "augment": {"inject_fraction": 0.1, "permute_fraction": 0.1, "distract_fraction": 0.1}}
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "ds"
            manifest = build(out, mix, lock, log=lambda *_: None)
            self.assertTrue((out / "sft" / "train.jsonl").is_file())
            self.assertGreater(manifest["splits"]["train"]["count"], 50)
            self.assertIn("adversarial", manifest["splits"]["train"]["by_family"])
            report = validate_dataset(out)
            self.assertTrue(report["ok"], report["errors"][:3])
            with self.assertRaises(FileExistsError):
                build(out, mix, lock, log=lambda *_: None)

    def test_validate_catches_group_leak(self):
        rec = next(iter(synthetic.policy_cases(1, "train")))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "records").mkdir()
            (root / "records" / "train.jsonl").write_text(json.dumps(rec) + "\n")
            (root / "records" / "dev.jsonl").write_text(json.dumps(dict(rec, id="other")) + "\n")
            report = validate_dataset(root)
            self.assertFalse(report["ok"])
            self.assertTrue(any("group" in e for e in report["errors"]))

    def test_balanced_take(self):
        items = [{"answer_key": "a"}] * 10 + [{"answer_key": "b"}] * 2
        taken = balanced_take(items, 6, "t")
        self.assertEqual(sum(1 for i in taken if i["answer_key"] == "b"), 2)
        self.assertEqual(len(taken), 6)


if __name__ == "__main__":
    unittest.main()


class SourcesTests(unittest.TestCase):
    def test_cache_dir_from_env_and_github_url(self):
        import os
        from qdm.data.sources import cache_dir, github_raw_url, load_lock, loader
        lock = load_lock()
        xs = lock["sources"]["xsum_factuality"]
        self.assertEqual(loader(xs), "github_csv")
        self.assertTrue(github_raw_url(dict(xs, revision="abc")).endswith("/abc/factuality_annotations_xsum_summaries.csv"))
        old = os.environ.get("QDM_CACHE")
        os.environ["QDM_CACHE"] = "/x"
        try:
            self.assertEqual(str(cache_dir()), "/x/sources")
        finally:
            os.environ.pop("QDM_CACHE") if old is None else os.environ.__setitem__("QDM_CACHE", old)
        for entry in lock["sources"].values():
            loader(entry)


class LineSeparatorTests(unittest.TestCase):
    def test_u2028_inside_state_survives_build_and_validate(self):
        from qdm.data.records import read_jsonl
        rec = next(iter(synthetic.policy_cases(1, "train")))
        rec["state"] = {"policy": "line one line two   end", "case": "x"}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "r.jsonl"
            path.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
            rows = list(read_jsonl(path))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["state"]["policy"], rec["state"]["policy"])

    def test_xsum_accepts_yes_no_strings(self):
        rows = [{"bbcid": 1, "system": "s", "summary": "sum", "is_factual": "yes", "document": "doc", "worker_id": "wid_0"},
                {"bbcid": 1, "system": "s", "summary": "sum", "is_factual": "no", "document": "doc", "worker_id": "wid_1"},
                {"bbcid": 1, "system": "s", "summary": "sum", "is_factual": "yes", "document": "doc", "worker_id": "wid_2"}]
        recs = list(public.xsum_factuality(rows, LOCK, "train"))
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["answer_key"], "yes")


class SplitAssignmentTests(unittest.TestCase):
    def test_public_groups_never_straddle_even_when_upstream_splits_overlap(self):
        import unittest.mock as mock
        from qdm.data import build as b
        rows = [{"passage": f"passage {i % 20}", "question": f"q{i}?", "answer": i % 2 == 0} for i in range(200)]
        lock = {"schema": 1, "tokenizer": {}, "sources": {"boolq": {"repo": "google/boolq", "revision": "r", "splits": {"train": "train", "dev": "validation"}}}}
        per_split = {"train": list(public.boolq(rows[:150], lock["sources"]["boolq"], "train")),
                     "dev": list(public.boolq(rows[150:], lock["sources"]["boolq"], "dev"))}
        mix = {"dev_ratio": 0.2, "test_frame_fraction_of_train_pool": 0.1, "test_frame_per_family": 10,
               "budgets": {"boolq": 100}, "augment": {"inject_fraction": 0, "permute_fraction": 0, "distract_fraction": 0}}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(b, "convert_public", return_value={"boolq": per_split}):
            manifest = b.build(Path(d) / "ds", mix, lock, log=lambda *_: None)
            self.assertTrue(validate_dataset(Path(d) / "ds")["ok"])
            self.assertGreater(manifest["splits"]["dev"]["count"], 0)
