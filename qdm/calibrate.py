"""Fit per-kind temperatures on a dev results file and save them for serving and reporting.

    python -m qdm.calibrate outputs/dev/results.jsonl --output outputs/dev/temperatures.json

The file is what qdm.client --temperatures and serve/decide.py read. Refit whenever the model
changes; temperatures are a property of one checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from qdm.report import _scored, fit_per_kind, load, summarize


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dev_results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = load(args.dev_results)
    temps = fit_per_kind(rows)
    before, after = summarize(rows), summarize(_scored(rows, temps))
    record = {"temperatures": temps, "fit_on": str(args.dev_results), "n": len(rows),
              "ece_before": before["ece"], "ece_after": after["ece"], "brier_before": before["brier"], "brier_after": after["brier"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))
    return 0


if __name__ == "__main__":
    sys.exit(main())
