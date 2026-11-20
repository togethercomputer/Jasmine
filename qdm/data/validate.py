"""Dataset checks that must pass before anything is trained on or uploaded.

- every record validates against the contract and has an answer
- ids unique; (normalized state, question, option set) unique across all splits, so
  permuted and distractor variants are allowed but exact repeats are not
- no group_id appears in more than one split (split isolation)
- augmented records live in the same split as their base record
- sft/ rows align with records/ (same ids, assistant turn equals the answer letter)
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path

from qdm.contract import ContractError, validate_record
from qdm.data.records import FAMILIES, LABEL_TIERS, state_key


def _read(path: Path):
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def validate_dataset(root: Path, max_errors: int = 50) -> dict:
    errors: list[str] = []

    def err(msg):
        if len(errors) < max_errors:
            errors.append(msg)

    splits = {s: _read(root / "records" / f"{s}.jsonl") for s in ("train", "dev", "test_frame")}
    ids: dict[str, str] = {}
    group_split: dict[str, str] = {}
    pair_seen: dict[tuple, str] = {}
    stats = {}
    for split, rows in splits.items():
        label_dist = defaultdict(Counter)
        for r in rows:
            try:
                validate_record(r, require_answer=True)
            except ContractError as exc:
                err(f"{split}:{r.get('id')}: {exc}")
                continue
            if r.get("family") not in FAMILIES:
                err(f"{split}:{r['id']}: bad family {r.get('family')}")
            if r.get("label_tier") not in LABEL_TIERS:
                err(f"{split}:{r['id']}: bad label_tier {r.get('label_tier')}")
            if r["id"] in ids:
                err(f"{split}:{r['id']}: duplicate id (also in {ids[r['id']]})")
            ids[r["id"]] = split
            g = r.get("group_id")
            if g in group_split and group_split[g] != split:
                err(f"{split}:{r['id']}: group {g} also in {group_split[g]}")
            group_split.setdefault(g, split)
            key = (state_key(r["state"]), r["question"], tuple((o["label"], o["key"]) for o in r["options"]))
            if key in pair_seen:
                err(f"{split}:{r['id']}: duplicate state+question+options of {pair_seen[key]}")
            pair_seen.setdefault(key, r["id"])
            label_dist[r["family"]][r["answer_key"]] += 1
        stats[split] = {"count": len(rows), "labels_by_family": {f: dict(c) for f, c in label_dist.items()}}
    for split, rows in splits.items():
        for r in rows:
            base = (r.get("provenance") or {}).get("base_id")
            if base and ids.get(base) != split:
                err(f"{split}:{r['id']}: base {base} is in {ids.get(base)}")
    for split in ("train", "dev"):
        sft = _read(root / "sft" / f"{split}.jsonl")
        by_id = {r["id"]: r for r in splits[split]}
        if sft and len(sft) != len(splits[split]):
            err(f"sft/{split}: {len(sft)} rows vs {len(splits[split])} records")
        for row in sft:
            rec = by_id.get(row.get("id"))
            if not rec:
                err(f"sft/{split}:{row.get('id')}: not in records")
                continue
            msgs = row.get("messages") or []
            if len(msgs) != 3 or msgs[-1].get("role") != "assistant" or msgs[-1].get("content") != rec["answer"]:
                err(f"sft/{split}:{row['id']}: assistant turn must be the answer letter")
            if "answer" in msgs[1].get("content", "") and '"answer"' in msgs[1]["content"]:
                err(f"sft/{split}:{row['id']}: gold leaked into the user payload")
    return {"ok": not errors, "errors": errors, "stats": stats}
