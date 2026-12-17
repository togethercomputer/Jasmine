"""Build the dataset: convert cached sources, generate synthetic families, split by group,
cap per budget with label balancing, augment, write records/ and sft/, and validate.

Outputs under <output>/:
  records/{train,dev,test_frame}.jsonl   full records with provenance (the audit trail)
  sft/{train,dev}.jsonl                  {"messages": [...], "id", "kind", "family"} for trainers
  manifest.json                          counts, hashes, lock and mix config copies
  validation.json                        the checks from qdm.data.validate
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from qdm.contract import messages
from qdm.data import augment, public, synthetic
from qdm.data.records import balanced_take, digest, rng_for, state_key
from qdm.data.sources import ROOT, load_lock, source_path, unpinned
from qdm.data.validate import validate_dataset

SPLITS = ("train", "dev", "test_frame")


def _read_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _write_jsonl(path: Path, rows) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w") as f:
        for row in rows:
            line = json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n"  # ASCII-safe: no raw U+2028 etc.
            f.write(line)
            h.update(line.encode())
    return h.hexdigest()


def _assign_split(record: dict, dev_fraction: float, test_fraction: float) -> str:
    """Every public record is placed by a hash of its group_id, so a group never straddles splits.

    Upstream train/validation splits are not trusted: BoolQ, for one, repeats passages across its
    own splits, which would leak a document from our train into our dev.
    """
    frac = int(digest(f"split:{record['group_id']}")[:8], 16) / 0xFFFFFFFF
    if frac < test_fraction:
        return "test_frame"
    if frac < test_fraction + dev_fraction:
        return "dev"
    return "train"


def convert_public(lock: dict, root: Path, strict: bool, log) -> dict[str, dict[str, list[dict]]]:
    """{source: {split: [records]}} for every cached source; missing caches are skipped unless strict."""
    out: dict[str, dict[str, list[dict]]] = {}
    for name, entry in lock["sources"].items():
        if name not in public.CONVERTERS:
            continue
        converter = public.CONVERTERS[name]
        per_split: dict[str, list[dict]] = {}
        for split in entry["splits"]:
            path = source_path(name, split, root)
            if not path.is_file():
                if strict:
                    raise FileNotFoundError(f"{name}/{split}: {path} missing; run scripts/fetch_sources.py")
                log(f"skip {name}/{split}: no cache at {path}")
                continue
            rows = list(_read_jsonl(path))
            if name == "banking77":
                names_path = path.parent / "label_names.json"
                label_names = json.loads(names_path.read_text()) if names_path.is_file() else sorted({r["label"] for r in rows})
                records = list(converter(rows, entry, split, label_names))
            else:
                records = list(converter(rows, entry, split))
            per_split[split] = records
            log(f"{name}/{split}: {len(rows)} rows -> {len(records)} records")
        if per_split:
            out[name] = per_split
    return out


def build(output: Path, mix: dict, lock: dict, root: Path = ROOT, strict: bool = False,
          synthetic_scale: float = 1.0, log=print) -> dict:
    if output.exists():
        raise FileExistsError(f"{output} exists; builders refuse to overwrite")
    budgets = mix["budgets"]
    dev_ratio, test_frac = mix["dev_ratio"], mix["test_frame_fraction_of_train_pool"]
    pools: dict[str, list[dict]] = {s: [] for s in SPLITS}

    for name, per_split in convert_public(lock, root, strict, log).items():
        budget = budgets.get(name, 0)
        by = defaultdict(list)
        for records in per_split.values():          # upstream splits are pooled, then re-split by group hash
            for r in records:
                by[_assign_split(r, dev_ratio, test_frac)].append(r)
        pools["train"] += balanced_take(by["train"], budget, f"take:{name}:train")
        pools["dev"] += balanced_take(by["dev"], max(1, int(budget * dev_ratio)), f"take:{name}:dev")
        pools["test_frame"] += balanced_take(by["test_frame"], mix["test_frame_per_family"], f"take:{name}:test_frame")
        log(f"{name}: pooled {sum(len(v) for v in by.values())} -> train {len(by['train'])} dev {len(by['dev'])} test_frame {len(by['test_frame'])} by group hash")

    for name, gen in synthetic.GENERATORS.items():
        budget = int(budgets.get(name, 0) * synthetic_scale)
        counts = {"train": budget, "dev": max(1, int(budget * dev_ratio)), "test_frame": int(mix["test_frame_per_family"] * synthetic_scale)}
        for split, n in counts.items():
            # generators emit two records per case; ask for enough cases, then balance down to n
            rows = list(gen(max(1, n), split))
            pools[split] += balanced_take(rows, n, f"take:{name}:{split}", key=lambda r: f"{r['kind']}:{r['answer_key']}")
            log(f"{name}/{split}: {len(rows)} generated -> {min(n, len(rows))} kept")

    # global dedupe on (normalized state, question); first split in SPLITS order wins
    seen: set[tuple[str, str]] = set()
    for split in SPLITS:
        kept = []
        for r in pools[split]:
            key = (state_key(r["state"]), r["question"])
            if key in seen:
                continue
            seen.add(key)
            kept.append(r)
        pools[split] = kept

    aug = mix["augment"]
    for split in ("train", "dev"):
        base = list(pools[split])
        rng = rng_for(f"augment:{split}")
        extra = []
        for r in base:
            u = rng.random()
            if u < aug["inject_fraction"]:
                extra.append(augment.inject(r))
            elif u < aug["inject_fraction"] + aug["permute_fraction"] and r["kind"] != "score":
                extra.append(augment.permute(r))
            elif u < aug["inject_fraction"] + aug["permute_fraction"] + aug["distract_fraction"]:
                d = augment.distract(r)
                if d:
                    extra.append(d)
        pools[split] = base + extra
        log(f"augment/{split}: +{len(extra)}")

    for split in SPLITS:
        rng_for(f"shuffle:{split}").shuffle(pools[split])

    hashes = {}
    for split in SPLITS:
        hashes[f"records/{split}.jsonl"] = _write_jsonl(output / "records" / f"{split}.jsonl", pools[split])
    for split in ("train", "dev"):
        rows = ({"id": r["id"], "kind": r["kind"], "family": r["family"], "messages": messages(r)} for r in pools[split])
        hashes[f"sft/{split}.jsonl"] = _write_jsonl(output / "sft" / f"{split}.jsonl", rows)

    def counts(rows, field):
        return dict(sorted(Counter(r[field] for r in rows).items()))

    manifest = {
        "splits": {s: {"count": len(pools[s]), "by_source": counts(pools[s], "source"), "by_family": counts(pools[s], "family"),
                       "by_kind": counts(pools[s], "kind"), "by_label_tier": counts(pools[s], "label_tier")} for s in SPLITS},
        "files": hashes, "mix": mix, "lock": lock, "unpinned_sources": unpinned(lock), "synthetic_scale": synthetic_scale,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    report = validate_dataset(output)
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["ok"]:
        raise RuntimeError(f"validation failed: {report['errors'][:5]}")
    return manifest
