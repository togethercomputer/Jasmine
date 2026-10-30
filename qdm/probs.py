"""Turn first-token logprobs into a probability distribution over the option letters.

A Jev-style decision returns a typed answer *with a probability*. An autoregressive
fine-tune returns a letter. The bridge is the logprob vector at the first generated token:
with the regex constraint from `qdm.contract.request_body` the model can only emit letters,
so renormalizing the letter logprobs gives a distribution over options.

Two caveats this module makes explicit:

1. Coverage. Providers cap `top_logprobs` (Together: 20). Letters missing from the returned
   alternatives are assigned `floor` (default: the smallest returned probability / 10) and the
   result is renormalized. `coverage` in the result tells you how much mass was observed.
2. Calibration. These are the model's preferences, not calibrated confidence. Fit and apply
   `qdm.calibration` on a held-out set before reporting them as probabilities.
"""
from __future__ import annotations

import math


def _first_token_alternatives(logprobs) -> dict[str, float]:
    """Extract {token: logprob} for the first generated token.

    Accepts the OpenAI-style structure (`content: [{token, logprob, top_logprobs: [...]}]`)
    and the Together-style structure (`tokens`, `token_logprobs`, `top_logprobs: [{tok: lp}]`).
    """
    if not isinstance(logprobs, dict):
        raise ValueError("logprobs must be an object")
    alts: dict[str, float] = {}
    if isinstance(logprobs.get("content"), list) and logprobs["content"]:
        first = logprobs["content"][0]
        for alt in first.get("top_logprobs") or []:
            alts[alt["token"]] = float(alt["logprob"])
        if "token" in first and "logprob" in first:
            alts.setdefault(first["token"], float(first["logprob"]))
        return alts
    top = logprobs.get("top_logprobs")
    if isinstance(top, list) and top:
        first = top[0]
        if isinstance(first, dict):
            alts.update({str(k): float(v) for k, v in first.items()})
        elif isinstance(first, list):  # some servers return a list of {token, logprob}
            alts.update({a["token"]: float(a["logprob"]) for a in first})
    tokens, token_lps = logprobs.get("tokens"), logprobs.get("token_logprobs")
    if tokens and token_lps and token_lps[0] is not None:
        alts.setdefault(str(tokens[0]), float(token_lps[0]))
    if not alts:
        raise ValueError("No first-token logprobs found")
    return alts


def letter_distribution(logprobs, labels: list[str], floor: float | None = None) -> dict:
    """Probability over `labels` from first-token logprobs.

    Returns {"probs": {label: p}, "coverage": observed mass fraction, "floored": [labels]}.
    Tokens are matched by stripping whitespace, so " A" and "A" both count for label A.
    """
    alts = _first_token_alternatives(logprobs)
    by_label: dict[str, float] = {}
    for tok, lp in alts.items():
        key = tok.strip()
        if key in labels:
            by_label[key] = max(lp, by_label.get(key, -math.inf))
    if not by_label:
        raise ValueError("None of the returned tokens is an option letter")
    observed = {k: math.exp(v) for k, v in by_label.items()}
    if floor is None:
        floor = min(observed.values()) / 10.0
    floored = [lab for lab in labels if lab not in observed]
    full = {lab: observed.get(lab, floor) for lab in labels}
    total = sum(full.values())
    probs = {lab: p / total for lab, p in full.items()}
    coverage = sum(observed.values()) / total
    return {"probs": probs, "coverage": min(coverage, 1.0), "floored": floored}


def expected_score(probs: dict[str, float], options: list[dict]) -> float:
    """Expected value of a `score` decision.

    Uses each option's numeric `value` when present, otherwise its 0-based position.
    The argmax letter is still the answer; this is the Jev-style scalar for ranking/thresholds.
    """
    total = 0.0
    for i, o in enumerate(options):
        v = o.get("value", i)
        total += probs.get(o["label"], 0.0) * float(v)
    return total


def confidence(probs: dict[str, float]) -> tuple[str, float]:
    """(argmax label, its probability)."""
    label = max(probs, key=probs.get)
    return label, probs[label]
