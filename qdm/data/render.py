"""Render sft/ chat rows to prompt/completion pairs with the base model's tokenizer.

    python -m qdm.data.render data/v1 --tokenizer Qwen/Qwen3.5-4B [--revision sha] [--max-seq-len 8192]

Writes instruction/{train,dev}.jsonl ({"prompt": ..., "completion": "<letter><eos>"}) plus
instruction/lengths.json, and asserts for every row that tokenize(prompt) + tokenize(completion)
equals tokenize(full chat) so completion-only loss masks exactly the letter. Rows longer than
--max-seq-len are dropped and counted; the local trainer (train/train_lora.py) renders on the
fly and does not need this step, but the Together API path and any token audit do.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys


def render_row(tokenizer, messages: list[dict]) -> tuple[str, str]:
    """Prompt = chat template with generation prompt, thinking off. Completion = letter + EOS."""
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return prompt, messages[-1]["content"] + tokenizer.eos_token


def aligned(tokenizer, prompt: str, completion: str) -> bool:
    p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    c = tokenizer(completion, add_special_tokens=False)["input_ids"]
    full = tokenizer(prompt + completion, add_special_tokens=False)["input_ids"]
    return p + c == full


def render_dir(root: Path, tokenizer, max_seq_len: int, log=print) -> dict:
    out_dir = root / "instruction"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for split in ("train", "dev"):
        src = root / "sft" / f"{split}.jsonl"
        if not src.is_file():
            continue
        lengths, dropped, misaligned = [], 0, 0
        with (out_dir / f"{split}.jsonl").open("w") as f:
            for line in src.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                prompt, completion = render_row(tokenizer, row["messages"])
                if not aligned(tokenizer, prompt, completion):
                    misaligned += 1
                    continue
                n = len(tokenizer(prompt + completion, add_special_tokens=False)["input_ids"])
                if n > max_seq_len:
                    dropped += 1
                    continue
                lengths.append(n)
                f.write(json.dumps({"id": row["id"], "kind": row["kind"], "family": row["family"],
                                    "prompt": prompt, "completion": completion}, ensure_ascii=False) + "\n")
        report[split] = {"rows": len(lengths), "dropped_over_max": dropped, "misaligned": misaligned,
                         "tokens": sum(lengths), "max": max(lengths) if lengths else 0,
                         "p50": int(statistics.median(lengths)) if lengths else 0,
                         "p95": sorted(lengths)[int(0.95 * len(lengths))] if lengths else 0}
        log(f"{split}: {report[split]}")
        if misaligned:
            raise RuntimeError(f"{split}: {misaligned} rows misaligned; the tokenizer/template cannot be used for completion-only loss")
    (out_dir / "lengths.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--tokenizer", required=True, help="HF id or local path; must be the training base model's tokenizer")
    parser.add_argument("--revision")
    parser.add_argument("--max-seq-len", type=int, default=8192)
    args = parser.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)
    render_dir(args.dataset, tok, args.max_seq_len)
    return 0


if __name__ == "__main__":
    sys.exit(main())
