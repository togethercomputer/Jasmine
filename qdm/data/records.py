"""Build contract-valid decision records with deterministic option order and stable ids."""
from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata

from qdm.contract import LABELS, validate_record

SEED = 20261103
FAMILIES = ("pairwise_preference", "rubric_score", "faithfulness", "criterion_check",
            "policy_routing", "tool_call", "adversarial")
LABEL_TIERS = ("human", "rule", "llm")


def read_jsonl(path):
    """Yield parsed rows. Iterates file lines (newline only); never use str.splitlines on JSONL,
    which also splits on U+2028/U+2029 and other separators that may appear inside strings."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def digest(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def normalized(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def state_key(state) -> str:
    return digest(normalized(state if isinstance(state, str) else json.dumps(state, sort_keys=True, ensure_ascii=False)))


def rng_for(value: str) -> random.Random:
    return random.Random(int(digest(f"{SEED}:{value}"), 16))


def make_record(*, source: str, record_id: str, family: str, kind: str, state, question: str,
                options: list[tuple[str, str] | tuple[str, str, float]], gold: str, label_tier: str,
                provenance: dict, group: str | None = None, soft_labels: dict | None = None,
                shuffle: bool | None = None) -> dict:
    """Assemble a record. `options` is a list of (key, description[, value]) in canonical order.

    Categorical options are shuffled deterministically per record id; score options never are.
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family}")
    if label_tier not in LABEL_TIERS:
        raise ValueError(f"unknown label tier {label_tier}")
    rid = f"{source}:{record_id}"
    opts = list(options)
    if shuffle is None:
        shuffle = kind != "score"
    if shuffle:
        rng_for(rid).shuffle(opts)
    if not 2 <= len(opts) <= len(LABELS):
        raise ValueError(f"{rid}: {len(opts)} options")
    tagged = []
    for i, o in enumerate(opts):
        item = {"label": LABELS[i], "key": o[0], "description": o[1]}
        if len(o) > 2:
            item["value"] = o[2]
        tagged.append(item)
    record = {"id": rid, "source": source, "family": family, "label_tier": label_tier, "kind": kind,
              "group_id": group or f"{source}:{state_key(state)}",
              "state": state, "question": question, "options": tagged, "answer_key": gold,
              "provenance": provenance}
    if soft_labels:
        record["soft_labels"] = soft_labels
    out = validate_record({k: v for k, v in record.items() if k not in ("family", "label_tier", "soft_labels")}, require_answer=True)
    out["family"], out["label_tier"] = family, label_tier
    if soft_labels:
        out["soft_labels"] = soft_labels
    return out


def balanced_take(items: list[dict], n: int, seed_key: str, key=lambda r: r["answer_key"]) -> list[dict]:
    """Round-robin over gold labels so the sample is as balanced as the pool allows."""
    buckets: dict[str, list] = {}
    for item in items:
        buckets.setdefault(key(item), []).append(item)
    rng = rng_for(seed_key)
    keys = sorted(buckets)
    for b in buckets.values():
        rng.shuffle(b)
    rng.shuffle(keys)
    out: list[dict] = []
    while len(out) < n:
        progressed = False
        for k in keys:
            if buckets[k] and len(out) < n:
                out.append(buckets[k].pop())
                progressed = True
        if not progressed:
            break
    return out
