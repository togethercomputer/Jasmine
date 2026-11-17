"""Draw the frozen human-labeled test set from records/test_frame.jsonl.

    python scripts/sample_test_frame.py data/v1 --per-family 350 --output data/v1/test

Writes test/items.jsonl (what annotators see: id, kind, family, state, question, options; no
gold) and test/key.jsonl (id -> source answer_key, kept out of the annotation tool). Also
writes test/annotation.csv with one row per item for a spreadsheet-based workflow. Freeze the
output by committing its sha256 (printed) before any training run looks at it.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdm.data.records import rng_for  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--per-family", type=int, default=350)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"{args.output} exists; the test set is frozen once drawn")
    rows = [json.loads(l) for l in (args.dataset / "records" / "test_frame.jsonl").read_text().splitlines() if l.strip()]
    by_family = defaultdict(list)
    for r in rows:
        by_family[r["family"]].append(r)
    chosen = []
    for family, items in sorted(by_family.items()):
        rng_for(f"test-sample:{family}").shuffle(items)
        chosen += items[: args.per_family]
    args.output.mkdir(parents=True)
    h = hashlib.sha256()
    with (args.output / "items.jsonl").open("w") as f, (args.output / "key.jsonl").open("w") as k, \
            (args.output / "annotation.csv").open("w", newline="") as c:
        writer = csv.writer(c)
        writer.writerow(["id", "kind", "family", "state", "question", "options", "annotator_answer_key", "confidence_1_to_5", "notes"])
        for r in chosen:
            item = {k_: r[k_] for k_ in ("id", "kind", "family", "state", "question", "options")}
            line = json.dumps(item, ensure_ascii=False) + "\n"
            f.write(line)
            h.update(line.encode())
            k.write(json.dumps({"id": r["id"], "source_answer_key": r["answer_key"], "label_tier": r["label_tier"]}) + "\n")
            state = r["state"] if isinstance(r["state"], str) else json.dumps(r["state"], ensure_ascii=False, indent=1)
            writer.writerow([r["id"], r["kind"], r["family"], state, r["question"],
                             "\n".join(f"{o['key']}: {o['description']}" for o in r["options"]), "", "", ""])
    counts = {f: min(len(v), args.per_family) for f, v in by_family.items()}
    print(json.dumps({"items": len(chosen), "by_family": counts, "items_sha256": h.hexdigest()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
