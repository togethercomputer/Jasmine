"""Build the dataset from the source cache and the synthetic generators.

    python scripts/build_dataset.py --output data/v1
    python scripts/build_dataset.py --output data/smoke --synthetic-scale 0.01   # tiny, offline

Public sources whose cache is missing are skipped with a warning; pass --strict to fail
instead (use --strict for any dataset you intend to train on). The builder refuses to
overwrite an existing output directory and validates its own output.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing

import argparse
import json
from pathlib import Path
import sys

from qdm.data.build import build
from qdm.data.sources import ROOT, load_lock, unpinned


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mix", type=Path, default=ROOT / "configs" / "data-mix.json")
    parser.add_argument("--strict", action="store_true", help="fail on missing source caches or unpinned sources")
    parser.add_argument("--synthetic-scale", type=float, default=1.0, help="multiply synthetic budgets (smoke builds)")
    args = parser.parse_args(argv)
    lock = load_lock()
    if args.strict and unpinned(lock):
        parser.error(f"unpinned sources {unpinned(lock)}; run scripts/lock_sources.py")
    mix = json.loads(args.mix.read_text())
    manifest = build(args.output, mix, lock, strict=args.strict, synthetic_scale=args.synthetic_scale)
    print(json.dumps({s: v["count"] for s, v in manifest["splits"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
