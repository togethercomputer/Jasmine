"""Trainer masking and collation, tested with a fake tokenizer so no model download is needed."""
import importlib.util
import sys
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("train_lora", Path(__file__).resolve().parents[1] / "train" / "train_lora.py")
train_lora = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_lora)


class FakeTokenizer:
    """Character-level tokenizer with a Qwen-shaped template; EOS is a single token."""
    eos_token = "<E>"
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=None):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        if add_generation_prompt:
            text += "<assistant>" + ("<nothink>" if enable_thinking is False else "")
        return text

    def __call__(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            if text.startswith("<E>", i):
                ids.append(1); i += 3
            else:
                ids.append(ord(text[i]) + 10); i += 1
        return {"input_ids": ids}


MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "B"}]


class TrainTests(unittest.TestCase):
    def test_labels_cover_only_letter_and_eos(self):
        enc = train_lora.encode(FakeTokenizer(), MSGS, max_len=1000)
        supervised = [t for t in enc["labels"] if t != -100]
        self.assertEqual(supervised, [ord("B") + 10, 1])
        self.assertEqual(len(enc["input_ids"]), len(enc["labels"]))
        self.assertTrue(enc["input_ids"][:-2] and all(l == -100 for l in enc["labels"][:-2]))

    def test_over_length_dropped(self):
        self.assertIsNone(train_lora.encode(FakeTokenizer(), MSGS, max_len=5))

    def test_settings_merge_rejects_unknown_keys(self):
        import json, tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"lora_r": 4, "suffix": "ignored", "_comment": "x"}, f)
        s = train_lora.load_settings(Path(f.name), {"model": "m"})
        self.assertEqual((s["lora_r"], s["model"]), (4, "m"))
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as g:
            json.dump({"nope": 1}, g)
        with self.assertRaises(SystemExit):
            train_lora.load_settings(Path(g.name), {})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
    def test_collate_pads_right(self):
        import torch
        batch = [train_lora.encode(FakeTokenizer(), MSGS, 1000), {"input_ids": [5, 6], "labels": [-100, 6]}]
        out = train_lora.collate(FakeTokenizer())(batch)
        self.assertEqual(out["input_ids"].shape, out["labels"].shape)
        self.assertEqual(int(out["attention_mask"][1].sum()), 2)
        self.assertEqual(int(out["labels"][1, -1]), -100)


if __name__ == "__main__":
    unittest.main()
