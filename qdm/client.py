"""Thin client for any OpenAI-compatible chat endpoint serving the model (Together, vLLM, SGLang).

    python -m qdm.client examples/faithfulness-noul.json --model together/Tev1-4B-experimental
    python -m qdm.client examples/faithfulness-noul.json --base-url http://localhost:8000/v1 --model qdm-4b-v0

Prints {"label", "key", "probs", "coverage", "expected_score"?}. With --temperatures (the file
written by qdm.calibrate) probabilities are calibrated per kind. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

from qdm.calibration import apply_temperature
from qdm.contract import request_body, select, validate_record
from qdm.probs import expected_score, letter_distribution

TOGETHER = "https://api.together.ai/v1"


def decide(record: dict, model: str, base_url: str = TOGETHER, api_key: str | None = None,
           temperatures: dict | None = None, timeout: float = 60.0, extra_body: dict | None = None,
           dialect: str | None = None) -> dict:
    rec = validate_record(record)
    body = request_body(rec, model, dialect=dialect or os.environ.get("QDM_DIALECT", "together"))
    if extra_body:
        body.update(extra_body)
    headers = {"Content-Type": "application/json", "User-Agent": "quality-decision-model/0.1"}
    key = api_key or os.environ.get("TOGETHER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        result = json.load(resp)
    choice = result["choices"][0]
    chosen = select(choice["message"].get("content"), rec["options"])
    labels = [o["label"] for o in rec["options"]]
    dist = letter_distribution(choice["logprobs"], labels)
    probs = dist["probs"]
    if temperatures:
        probs = apply_temperature(probs, labels, temperatures.get(rec["kind"], 1.0))
    out = {"label": chosen["label"], "key": chosen["key"], "probs": probs, "coverage": dist["coverage"],
           "argmax_label": max(probs, key=probs.get), "usage": result.get("usage")}
    if rec["kind"] == "score":
        out["expected_score"] = expected_score(probs, rec["options"])
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("record", type=Path)
    parser.add_argument("--model", default=os.environ.get("QDM_MODEL") or os.environ.get("TOGETHER_MODEL"))
    parser.add_argument("--base-url", default=os.environ.get("QDM_BASE_URL", TOGETHER))
    parser.add_argument("--dialect", choices=("together", "vllm"), default=os.environ.get("QDM_DIALECT", "together"),
                        help="how the server spells the regex constraint (vLLM: structured_outputs)")
    parser.add_argument("--temperatures", type=Path, help="temperatures.json from qdm.calibrate")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.model:
        parser.error("set --model, QDM_MODEL, or TOGETHER_MODEL")
    record = json.loads(args.record.read_text())
    if args.dry_run:
        print(json.dumps(request_body(record, args.model), indent=2))
        return 0
    temps = json.loads(args.temperatures.read_text())["temperatures"] if args.temperatures else None
    try:
        print(json.dumps(decide(record, args.model, args.base_url, temperatures=temps, dialect=args.dialect)))
    except urllib.error.HTTPError as exc:
        print(f"HTTP {exc.code}: {exc.read()[:500]!r}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
