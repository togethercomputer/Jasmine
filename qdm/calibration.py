"""Post-hoc calibration and proper-scoring metrics for letter distributions.

Why this exists: supervised fine-tuning on one-hot letters makes a model overconfident, and
that overconfidence is what makes "probability" from logprobs unusable as a product signal.
Temperature scaling (Guo et al., 2017) fixes most of it with one scalar fit on a dev set, with
no retraining. Fit per `kind` (choice / score / noul) because their confidence profiles differ.

All functions take distributions as {label: prob} or lists of probs aligned to a label order.
Metrics follow the standard definitions: Brier (multi-class, sum over options), NLL, and
expected calibration error over equal-width confidence bins.
"""
from __future__ import annotations

import math


def _as_list(probs, labels: list[str]) -> list[float]:
    if isinstance(probs, dict):
        return [float(probs.get(l, 0.0)) for l in labels]
    return [float(p) for p in probs]


def apply_temperature(probs, labels: list[str], temperature: float) -> dict[str, float]:
    """softmax(log p / T) over the given labels. T > 1 softens, T < 1 sharpens."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    ps = _as_list(probs, labels)
    logits = [math.log(max(p, 1e-12)) / temperature for p in ps]
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    s = sum(exps)
    return {l: e / s for l, e in zip(labels, exps)}


def nll(probs, labels: list[str], gold: str) -> float:
    ps = dict(zip(labels, _as_list(probs, labels)))
    return -math.log(max(ps[gold], 1e-12))


def brier(probs, labels: list[str], gold: str) -> float:
    """Multi-class Brier score: sum_k (p_k - 1[k == gold])^2. Lower is better; 0 is perfect."""
    ps = _as_list(probs, labels)
    return sum((p - (1.0 if l == gold else 0.0)) ** 2 for l, p in zip(labels, ps))


def fit_temperature(rows: list[dict], lo: float = 0.05, hi: float = 20.0, iters: int = 100) -> float:
    """Fit one temperature minimizing mean NLL over rows of {probs, labels, gold}.

    Golden-section search on log T; NLL in T is unimodal for softmax rescaling in practice.
    Returns 1.0 for an empty input.
    """
    if not rows:
        return 1.0

    def loss(log_t: float) -> float:
        t = math.exp(log_t)
        return sum(nll(apply_temperature(r["probs"], r["labels"], t), r["labels"], r["gold"]) for r in rows) / len(rows)

    a, b = math.log(lo), math.log(hi)
    gr = (math.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = loss(c), loss(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = loss(d)
    return math.exp((a + b) / 2)


def reliability(rows: list[dict], bins: int = 10) -> list[dict]:
    """Reliability table over rows of {probs, labels, gold}.

    Each row contributes its argmax confidence and whether the argmax was correct.
    Returns one entry per non-empty bin: {lo, hi, n, confidence, accuracy, gap}.
    """
    if bins < 1:
        raise ValueError("bins must be >= 1")
    table = [{"lo": i / bins, "hi": (i + 1) / bins, "n": 0, "conf_sum": 0.0, "acc_sum": 0.0} for i in range(bins)]
    for r in rows:
        ps = dict(zip(r["labels"], _as_list(r["probs"], r["labels"])))
        label = max(ps, key=ps.get)
        conf = ps[label]
        idx = min(int(conf * bins), bins - 1)
        b = table[idx]
        b["n"] += 1
        b["conf_sum"] += conf
        b["acc_sum"] += 1.0 if label == r["gold"] else 0.0
    out = []
    for b in table:
        if b["n"]:
            conf, acc = b["conf_sum"] / b["n"], b["acc_sum"] / b["n"]
            out.append({"lo": b["lo"], "hi": b["hi"], "n": b["n"], "confidence": conf,
                        "accuracy": acc, "gap": conf - acc})
    return out


def ece(rows: list[dict], bins: int = 10) -> float:
    """Expected calibration error: n-weighted mean |confidence - accuracy| across bins."""
    table = reliability(rows, bins)
    n = sum(b["n"] for b in table)
    return sum(b["n"] * abs(b["gap"]) for b in table) / n if n else 0.0
