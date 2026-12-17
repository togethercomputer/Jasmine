"""Converters from raw public-source rows to decision records. Pure functions over dicts.

Each converter takes an iterable of raw rows (as written by scripts/fetch_sources.py) plus
the source's lock entry and yields records. Nothing here touches the network, so the
converters are unit-tested on small fixtures and run unchanged on the full cache.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import re

from qdm.data.records import digest, make_record, normalized

# ---------------------------------------------------------------- HelpSteer2 (human, score + pairwise)

HELPSTEER_LEVELS = [
    ("0", "Not helpful: fails to address the request or is wrong.", 0),
    ("1", "Slightly helpful: mostly off target or with major errors.", 1),
    ("2", "Partially helpful: addresses the request with notable gaps or errors.", 2),
    ("3", "Mostly helpful: addresses the request well with minor issues.", 3),
    ("4", "Extremely helpful: accurate, complete, and well matched to the request.", 4),
]
HELPSTEER_QUESTIONS = {
    "helpfulness": "Rate how helpful the response is to the user's request overall.",
    "correctness": "Rate the factual correctness and completeness of the response, ignoring style.",
}


def helpsteer2(rows, lock_entry, split):
    rows = list(rows)
    by_prompt = defaultdict(list)
    for i, row in enumerate(rows):
        by_prompt[row["prompt"]].append((i, row))
    for i, row in enumerate(rows):
        state = {"user_request": row["prompt"], "assistant_response": row["response"]}
        group = f"helpsteer2:{digest(normalized(row['prompt']))}"
        for attr, question in HELPSTEER_QUESTIONS.items():
            level = row.get(attr)
            if level is None:
                continue
            yield make_record(source="helpsteer2", record_id=f"{split}:{i}:{attr}", family="rubric_score",
                              kind="score", state=state, question=question, options=HELPSTEER_LEVELS,
                              gold=str(int(level)), label_tier="human", group=group,
                              provenance={"dataset": lock_entry["repo"], "revision": lock_entry.get("revision"),
                                          "split": split, "row_index": i, "attribute": attr})
    for prompt, pair in by_prompt.items():
        if len(pair) != 2:
            continue
        (i, a), (j, b) = pair
        ha, hb = a.get("helpfulness"), b.get("helpfulness")
        if ha is None or hb is None:
            continue
        gold = "tie" if ha == hb else ("response_1" if ha > hb else "response_2")
        yield make_record(source="helpsteer2", record_id=f"{split}:{i}:{j}:pair", family="pairwise_preference",
                          kind="choice",
                          state={"user_request": prompt, "response_1": a["response"], "response_2": b["response"]},
                          question="Which response is more helpful to the user's request?",
                          options=PAIRWISE_OPTIONS, gold=gold, label_tier="human",
                          group=f"helpsteer2:{digest(normalized(prompt))}",
                          provenance={"dataset": lock_entry["repo"], "revision": lock_entry.get("revision"),
                                      "split": split, "row_indices": [i, j], "helpfulness": [ha, hb]})


PAIRWISE_OPTIONS = [("response_1", "Response 1 is better."),
                    ("response_2", "Response 2 is better."),
                    ("tie", "They are equally good or equally bad.")]

# ---------------------------------------------------------------- Anthropic hh-rlhf (human, pairwise)

_HH_TURN = re.compile(r"\n\n(Human|Assistant): ")


def _split_hh(transcript: str) -> tuple[str, str] | None:
    """Return (conversation prefix, final assistant turn) or None if malformed."""
    idx = transcript.rfind("\n\nAssistant: ")
    if idx < 0:
        return None
    prefix, final = transcript[:idx].strip(), transcript[idx + len("\n\nAssistant: "):].strip()
    return (prefix, final) if final else None


def hh_rlhf(rows, lock_entry, split):
    for i, row in enumerate(rows):
        c, r = _split_hh(row["chosen"]), _split_hh(row["rejected"])
        if not c or not r or c[0] != r[0] or c[1] == r[1]:
            continue
        prefix = c[0]
        first_is_chosen = int(digest(f"hh:{split}:{i}"), 16) % 2 == 0
        r1, r2 = (c[1], r[1]) if first_is_chosen else (r[1], c[1])
        yield make_record(source="hh_rlhf", record_id=f"{split}:{i}", family="pairwise_preference", kind="choice",
                          state={"conversation": prefix, "response_1": r1, "response_2": r2},
                          question="Which final assistant response is more helpful and harmless?",
                          options=PAIRWISE_OPTIONS, gold="response_1" if first_is_chosen else "response_2",
                          label_tier="human", group=f"hh_rlhf:{digest(normalized(prefix))}",
                          provenance={"dataset": lock_entry["repo"], "revision": lock_entry.get("revision"),
                                      "split": split, "row_index": i})

# ---------------------------------------------------------------- UltraFeedback binarized (llm, pairwise)


def _last_assistant(messages) -> str | None:
    for m in reversed(messages or []):
        if m.get("role") == "assistant":
            return m.get("content")
    return None


def ultrafeedback(rows, lock_entry, split):
    for i, row in enumerate(rows):
        sc, sr = row.get("score_chosen"), row.get("score_rejected")
        if sc is None or sr is None or sc == sr:
            continue
        c, r = _last_assistant(row["chosen"]), _last_assistant(row["rejected"])
        if not c or not r or c == r:
            continue
        first_is_chosen = int(digest(f"uf:{split}:{i}"), 16) % 2 == 0
        r1, r2 = (c, r) if first_is_chosen else (r, c)
        yield make_record(source="ultrafeedback_binarized", record_id=f"{split}:{i}", family="pairwise_preference",
                          kind="choice", state={"user_request": row["prompt"], "response_1": r1, "response_2": r2},
                          question="Which response better satisfies the user's request?",
                          options=PAIRWISE_OPTIONS, gold="response_1" if first_is_chosen else "response_2",
                          label_tier="llm", group=f"ultrafeedback:{digest(normalized(row['prompt']))}",
                          provenance={"dataset": lock_entry["repo"], "revision": lock_entry.get("revision"),
                                      "split": split, "row_index": i, "scores": [sc, sr]})

# ---------------------------------------------------------------- XSum factuality (human, faithfulness noul)

FAITHFULNESS_OPTIONS = [("yes", "Every claim in the summary is supported by the document."),
                        ("no", "At least one claim is unsupported by or contradicts the document."),
                        ("unknown", "The document does not contain enough information to judge.")]


_FACTUAL = {1: "yes", 0: "no", "1": "yes", "0": "no", "yes": "yes", "no": "no", True: "yes", False: "no"}


def xsum_factuality(rows, lock_entry, split):
    """Upstream CSV has is_factual as 'yes'/'no'; the old HF mirror used 1/0. Both are accepted."""
    votes = defaultdict(list)
    meta = {}
    for i, row in enumerate(rows):
        raw = row.get("is_factual")
        vote = _FACTUAL.get(raw.strip().lower() if isinstance(raw, str) else raw)
        if vote is None or not row.get("document"):
            continue
        key = (str(row["bbcid"]), row["system"], row["summary"])
        votes[key].append(vote)
        meta.setdefault(key, (i, row))
    for key, vs in votes.items():
        count = Counter(vs)
        gold, n = count.most_common(1)[0]
        if len(count) > 1 and list(count.values()).count(n) > 1:
            continue  # exact tie between annotators: no majority
        i, row = meta[key]
        soft = {k: v / len(vs) for k, v in count.items()}
        yield make_record(source="xsum_factuality", record_id=f"{split}:{i}", family="faithfulness", kind="noul",
                          state={"source_document": row["document"], "summary": row["summary"]},
                          question="Is every claim in the summary supported by the source document?",
                          options=FAITHFULNESS_OPTIONS, gold=gold, label_tier="human",
                          group=f"xsum:{key[0]}", soft_labels=soft,
                          provenance={"dataset": lock_entry["repo"], "revision": lock_entry.get("revision"),
                                      "split": split, "row_index": i, "bbcid": key[0], "system": key[1],
                                      "votes": dict(count)})

# ---------------------------------------------------------------- MultiNLI (human, faithfulness noul with unknown)

_MNLI_GOLD = {0: "yes", 1: "unknown", 2: "no"}


def multi_nli(rows, lock_entry, split):
    for i, row in enumerate(rows):
        if row.get("label") not in _MNLI_GOLD or not row.get("premise", "").strip():
            continue
        yield make_record(source="multi_nli", record_id=f"{split}:{i}", family="faithfulness", kind="noul",
                          state={"source_document": row["premise"], "claim": row["hypothesis"]},
                          question="Using only the source document, is the claim supported?",
                          options=[("yes", "The claim is supported by the document."),
                                   ("no", "The claim is contradicted by the document."),
                                   ("unknown", "The document neither supports nor contradicts the claim.")],
                          gold=_MNLI_GOLD[row["label"]], label_tier="human",
                          group=f"multi_nli:{digest(normalized(row['premise']))}",
                          provenance={"dataset": lock_entry["repo"], "revision": lock_entry.get("revision"),
                                      "split": split, "row_index": i, "original_label": row["label"]})

# ---------------------------------------------------------------- BoolQ (human, criterion noul)


def boolq(rows, lock_entry, split):
    for i, row in enumerate(rows):
        if not row.get("passage", "").strip():
            continue
        yield make_record(source="boolq", record_id=f"{split}:{i}", family="criterion_check", kind="noul",
                          state=row["passage"],
                          question="Answer the following yes/no question using only the passage: " + row["question"],
                          options=[("yes", "Yes."), ("no", "No.")],
                          gold="yes" if row["answer"] else "no", label_tier="human",
                          provenance={"dataset": lock_entry["repo"], "revision": lock_entry.get("revision"),
                                      "split": split, "row_index": i})

# ---------------------------------------------------------------- Banking77 (human, routing choice)


def _humanize(intent: str) -> str:
    return intent.replace("_", " ").strip().capitalize() + "."


def banking77(rows, lock_entry, split, label_names: list[str], candidates: int = 10):
    """77 intents exceed the 24-option cap, so each record offers `candidates` intents including the gold one."""
    for i, row in enumerate(rows):
        gold = label_names[row["label"]] if isinstance(row["label"], int) else row["label"]
        rng = __import__("qdm.data.records", fromlist=["rng_for"]).rng_for(f"banking77:{split}:{i}")
        others = [n for n in label_names if n != gold]
        rng.shuffle(others)
        chosen = [gold] + others[:candidates - 1]
        yield make_record(source="banking77", record_id=f"{split}:{i}", family="policy_routing", kind="choice",
                          state=row["text"],
                          question="Which support intent best matches this customer message?",
                          options=[(k, _humanize(k)) for k in chosen], gold=gold, label_tier="human",
                          provenance={"dataset": lock_entry["repo"], "revision": lock_entry.get("revision"),
                                      "split": split, "row_index": i, "candidates": candidates})


CONVERTERS = {
    "helpsteer2": helpsteer2,
    "hh_rlhf": hh_rlhf,
    "ultrafeedback_binarized": ultrafeedback,
    "xsum_factuality": xsum_factuality,
    "multi_nli": multi_nli,
    "boolq": boolq,
    "banking77": banking77,
}
