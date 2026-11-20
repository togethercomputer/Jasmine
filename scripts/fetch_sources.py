"""Download every pinned source split to .cache/sources/<name>/<split>.jsonl as raw rows.

    python scripts/fetch_sources.py [--only helpsteer2,boolq] [--allow-unpinned]

Needs huggingface.co and the `datasets` package (`pip install -e .[data]`). Builders read
the JSONL cache and never touch the network, so this is the only step that needs Hugging Face.
The xsum_factuality source is joined to its articles here because the annotations file has
no document text.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing

import argparse
import csv
import io
import json
import sys
import urllib.request

from qdm.data.sources import github_raw_url, load_lock, loader, source_path, unpinned


def _write(path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def _github_csv_rows(src):
    with urllib.request.urlopen(github_raw_url(src), timeout=120) as r:
        text = r.read().decode("utf-8")
    for row in csv.DictReader(io.StringIO(text)):
        for k, v in list(row.items()):
            if isinstance(v, str) and v.lstrip("-").isdigit():
                row[k] = int(v)
        yield row


def _load(src, split_expr):
    from datasets import concatenate_datasets, load_dataset
    parts = []
    for part in split_expr.split("+"):
        parts.append(load_dataset(src["repo"], src.get("config"), split=part, revision=src.get("revision")))
    return parts[0] if len(parts) == 1 else concatenate_datasets(parts)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", help="comma-separated source names")
    parser.add_argument("--allow-unpinned", action="store_true")
    parser.add_argument("--force", action="store_true", help="re-download splits that are already cached")
    args = parser.parse_args(argv)
    lock = load_lock()
    missing = unpinned(lock)
    if missing and not args.allow_unpinned:
        parser.error(f"unpinned sources {missing}; run scripts/lock_sources.py or pass --allow-unpinned")
    wanted = set(args.only.split(",")) if args.only else set(lock["sources"])

    def cached(name, split):
        return source_path(name, split).is_file() and not args.force

    articles = {}
    if "xsum_factuality" in wanted and not cached("xsum_factuality", "train"):
        xs = lock["sources"]["xsum"]
        for row in _load(xs, xs["splits"]["all"]):
            articles[str(row["id"])] = row["document"]
        print(f"xsum: {len(articles)} articles loaded for the join")

    for name in sorted(wanted):
        src = lock["sources"][name]
        if name == "xsum":
            continue  # join-only; consumed above
        for split, expr in src["splits"].items():
            if cached(name, split):
                print(f"{name}/{split}: cached at {source_path(name, split)}")
                continue
            if loader(src) == "github_csv":
                rows = _github_csv_rows(src)
                ds = None
            else:
                ds = _load(src, expr)
                rows = (dict(r) for r in ds)
            if name == "xsum_factuality":
                rows = ({**r, "document": articles.get(str(r["bbcid"]))} for r in rows)
                rows = (r for r in rows if r["document"])
            n = _write(source_path(name, split), rows)
            label_feature = getattr(ds.features.get("label"), "names", None) if ds is not None else None
            if label_feature:
                (source_path(name, split).parent / "label_names.json").write_text(json.dumps(label_feature))
            print(f"{name}/{split}: {n} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
