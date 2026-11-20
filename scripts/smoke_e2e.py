"""Offline end-to-end smoke test: build a tiny dataset, train a tiny model, evaluate, calibrate, report.

    python scripts/smoke_e2e.py --workdir /tmp/qdm-smoke

Builds a throwaway Qwen2-architecture model (2 layers, 64 hidden) and a BPE tokenizer with a
Qwen-style chat template from the smoke data itself, so it needs no network and no GPU. It
proves the plumbing (contract -> builder -> trainer masking -> local evaluator -> calibration
-> report), not model quality. Needs the `train` extra.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and not enable_thinking %}{{ '<think>\\n\\n</think>\\n\\n' }}{%- endif %}"
    "{%- endif %}"
)


def make_tiny_model(dataset: Path, out: Path):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    texts = []
    for line in (dataset / "sft" / "train.jsonl").read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        for m in json.loads(line)["messages"]:
            texts.append(m["content"])
    bpe = Tokenizer(models.BPE(unk_token="<|endoftext|>"))
    bpe.pre_tokenizer = pre_tokenizers.Whitespace()
    bpe.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=2000, special_tokens=specials, initial_alphabet=list("ABCDEFGHIJKLMNOPQRSTUVWX")))
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                  additional_special_tokens=["<|im_start|>", "<think>", "</think>"])
    tok.chat_template = CHAT_TEMPLATE
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=True)
    model = Qwen2ForCausalLM(cfg)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    return out


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT, **kw)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args(argv)
    w = args.workdir
    if w.exists():
        shutil.rmtree(w)
    w.mkdir(parents=True)
    py = sys.executable
    run([py, "scripts/build_dataset.py", "--output", w / "data", "--synthetic-scale", "0.02"])
    base = make_tiny_model(w / "data", w / "tiny-base")
    run([py, "-m", "qdm.data.render", w / "data", "--tokenizer", base, "--max-seq-len", "1024"])
    run([py, "train/train_lora.py", "--config", "configs/sft-qwen3.5-4b.json", "--model", base, "--data", w / "data",
         "--output", w / "run", "--max-steps", str(args.steps), "--max-seq-length", "1024", "--no-bf16", "--merge"])
    run([py, "-m", "qdm.evaluate", "--provider", "local", "--model", w / "run" / "merged",
         "--records", w / "data" / "records" / "dev.jsonl", "--output", w / "eval-dev", "--max-len", "1024"])
    run([py, "-m", "qdm.evaluate", "--provider", "local", "--model", base, "--adapter", w / "run" / "adapter",
         "--records", w / "data" / "records" / "test_frame.jsonl", "--output", w / "eval-test", "--max-len", "1024"])
    run([py, "-m", "qdm.calibrate", w / "eval-dev" / "results.jsonl", "--output", w / "temperatures.json"])
    run([py, "-m", "qdm.report", w / "eval-test" / "results.jsonl", "--calibrate", w / "eval-dev" / "results.jsonl"])
    print("smoke e2e OK:", w)
    return 0


if __name__ == "__main__":
    sys.exit(main())
