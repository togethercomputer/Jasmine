"""Evaluate a decision model on records/*.jsonl and write results.jsonl for qdm.report.

Two providers:
  endpoint  any OpenAI-compatible chat server (Together, vLLM, SGLang). Probabilities come from
            first-token logprobs. Standard library only.
  local     load the model with transformers (base + optional adapter) and read the letter
            logits directly: exact distribution, no serving stack. Needs the `train` extra.

    python -m qdm.evaluate --provider endpoint --model qdm-4b-v0 --base-url http://localhost:8000/v1 \
        --records data/v1/records/dev.jsonl --output outputs/dev
    python -m qdm.evaluate --provider local --model runs/qdm-4b-v0/merged \
        --records data/v1/records/dev.jsonl --output outputs/dev

Output rows carry everything qdm.report needs: id, kind, family, labels, gold, probs, valid,
pred, latency_ms, permutation_group, answer_key_by_label. report.json holds the summary.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from qdm.client import TOGETHER, decide
from qdm.contract import messages, validate_record
from qdm.data.records import read_jsonl
from qdm.report import summarize


def read_records(path: Path, limit: int | None) -> list[dict]:
    rows = list(read_jsonl(path))
    rows = [validate_record(r, require_answer=True) | {k: r[k] for k in ("family", "label_tier", "permutation_group") if k in r} for r in rows]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("record ids must be unique")
    return rows[:limit] if limit else rows


def result_row(rec: dict, probs: dict | None, pred: str | None, latency_ms: float, error: str | None = None) -> dict:
    labels = [o["label"] for o in rec["options"]]
    row = {"id": rec["id"], "kind": rec["kind"], "family": rec.get("family"), "labels": labels, "gold": rec["answer"],
           "answer_key_by_label": {o["label"]: o["key"] for o in rec["options"]}, "latency_ms": round(latency_ms, 1),
           "valid": probs is not None and pred in labels, "pred": pred, "probs": probs or {l: 1 / len(labels) for l in labels}}
    if rec.get("permutation_group"):
        row["permutation_group"] = rec["permutation_group"]
    if error:
        row["error"] = error
    return row


def run_endpoint(records, model, base_url, concurrency, dialect: str = "together") -> list[dict]:
    def one(rec):
        t0 = time.monotonic()
        try:
            out = decide(rec, model, base_url, dialect=dialect)
            return result_row(rec, out["probs"], out["label"], (time.monotonic() - t0) * 1000)
        except Exception as exc:  # noqa: BLE001 - every failure must land in the results file
            return result_row(rec, None, None, (time.monotonic() - t0) * 1000, f"{type(exc).__name__}: {str(exc)[:200]}")
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(one, records))


def run_local(records, model_path, adapter, batch_size, max_len) -> list[dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    letter_ids = {}

    def ids_for(label):
        if label not in letter_ids:
            ids = tok(label, add_special_tokens=False)["input_ids"]
            if len(ids) != 1:
                raise ValueError(f"label {label!r} is not a single token in this tokenizer")
            letter_ids[label] = ids[0]
        return letter_ids[label]

    out = []
    for i in range(0, len(records), batch_size):
        batch = records[i: i + batch_size]
        prompts = [tok.apply_chat_template(messages({k: v for k, v in r.items() if k not in ("answer", "answer_key")}),
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(device)
        t0 = time.monotonic()
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        dt = (time.monotonic() - t0) * 1000 / len(batch)
        for r, row_logits in zip(batch, logits):
            labels = [o["label"] for o in r["options"]]
            sub = torch.stack([row_logits[ids_for(l)] for l in labels])
            probs = torch.softmax(sub, dim=0).tolist()
            dist = dict(zip(labels, probs))
            out.append(result_row(r, dist, max(dist, key=dist.get), dt))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=["endpoint", "local"], required=True)
    parser.add_argument("--model", required=True, help="endpoint model name, or local path / HF id of base or merged model")
    parser.add_argument("--adapter", help="local: PEFT adapter directory to load on top of --model")
    parser.add_argument("--base-url", default=TOGETHER)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--dialect", choices=("together", "vllm"), default=os.environ.get("QDM_DIALECT", "together"), help="endpoint: regex-constraint spelling")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=8192)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"{args.output} exists; choose a fresh output directory")
    records = read_records(args.records, args.limit)
    t0 = time.monotonic()
    if args.provider == "endpoint":
        rows = run_endpoint(records, args.model, args.base_url, args.concurrency, args.dialect)
    else:
        rows = run_local(records, args.model, args.adapter, args.batch_size, args.max_len)
    args.output.mkdir(parents=True)
    with (args.output / "results.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {"provider": args.provider, "model": args.model, "adapter": args.adapter, "records": str(args.records),
              "records_sha256": hashlib.sha256(args.records.read_bytes()).hexdigest(), "n": len(rows),
              "errors": sum(1 for r in rows if r.get("error")), "wall_seconds": round(time.monotonic() - t0, 1),
              "summary": summarize(rows)}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report["summary"][k] for k in ("n", "valid_rate", "accuracy", "ece", "brier")}))
    return 0 if report["errors"] == 0 and report["summary"]["valid_rate"] == 1.0 else 1


if __name__ == "__main__":
    sys.exit(main())
