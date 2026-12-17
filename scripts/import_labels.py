"""Merge annotator CSVs into records/test.jsonl with majority labels, soft labels, and agreement.

    python scripts/import_labels.py data/v1/test --annotations ann1.csv ann2.csv [adjudication.csv] \
        --output data/v1/records/test.jsonl

Each CSV is the annotation.csv template filled in (annotator_answer_key per row). With two
annotators the label is their agreement; disagreements take the adjudication file's answer
or are dropped (counted). Agreement per family is printed and saved next to the output as
agreement.json; that number is the ceiling any model score should be read against.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdm.contract import validate_record  # noqa: E402
from qdm.data.records import read_jsonl  # noqa: E402


def read_csv(path: Path) -> dict[str, str]:
    out = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            ans = (row.get("annotator_answer_key") or "").strip()
            if ans:
                out[row["id"]] = ans
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test_dir", type=Path)
    parser.add_argument("--annotations", type=Path, nargs="+", required=True, help="two annotator CSVs, optionally a third adjudication CSV")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    items = {r["id"]: r for r in read_jsonl(args.test_dir / "items.jsonl")}
    sheets = [read_csv(p) for p in args.annotations]
    primary, adjud = sheets[:2], (sheets[2] if len(sheets) > 2 else {})
    agree, total, dropped = defaultdict(int), defaultdict(int), Counter()
    out = []
    for iid, item in items.items():
        votes = [s[iid] for s in primary if iid in s]
        valid_keys = {o["key"] for o in item["options"]}
        votes = [v for v in votes if v in valid_keys]
        if not votes:
            dropped["unlabeled"] += 1
            continue
        fam = item["family"]
        total[fam] += 1
        count = Counter(votes)
        if len(votes) >= 2 and len(count) == 1:
            agree[fam] += 1
            gold = votes[0]
        elif adjud.get(iid) in valid_keys:
            gold = adjud[iid]
        elif len(votes) == 1:
            gold = votes[0]
        else:
            dropped["disagreement_unadjudicated"] += 1
            continue
        rec = dict(item, answer_key=gold, label_tier="human", source=item["id"].split(":")[0],
                   soft_labels={k: v / len(votes) for k, v in count.items()},
                   provenance={"annotation": "frozen-test", "votes": dict(count), "adjudicated": iid in adjud})
        v = validate_record(rec, require_answer=True)
        v.update({"family": fam, "label_tier": "human", "soft_labels": rec["soft_labels"]})
        out.append(v)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    agreement = {fam: {"n": total[fam], "agreement": agree[fam] / total[fam]} for fam in total}
    (args.output.parent / "agreement.json").write_text(json.dumps({"by_family": agreement, "dropped": dict(dropped), "n": len(out)}, indent=2) + "\n")
    print(json.dumps({"n": len(out), "agreement": agreement, "dropped": dict(dropped)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
