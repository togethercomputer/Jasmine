"""Summarize an evaluation results file: accuracy, validity, calibration, permutation consistency.

    python -m qdm.report outputs/run/results.jsonl [--calibrate outputs/dev/results.jsonl]

Each results line is a JSON object with at least:
  id, kind, labels (list), gold (label), probs ({label: p}) and optionally
  valid (bool), permutation_group (str: rows that are the same decision with options reordered),
  answer_key_by_label ({label: key}, needed for permutation consistency).

With --calibrate, a per-kind temperature is fit on the dev file and applied before scoring,
and both raw and calibrated metrics are reported. `qdm.probs.letter_distribution` produces
`probs`; the evaluation runner that calls the endpoint is left to tev1's scripts/evaluate.py,
which this report reads after a small adapter (see docs/04-evaluation.md).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from qdm.calibration import apply_temperature, brier, ece, fit_temperature


def load(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        lines = [(n, l) for n, l in enumerate(f, 1) if l.strip()]
    for n, line in lines:
        row = json.loads(line)
        for field in ("id", "labels", "gold", "probs"):
            if field not in row:
                raise ValueError(f"{path}:{n}: missing {field}")
        row.setdefault("kind", "choice")
        row.setdefault("valid", True)
        rows.append(row)
    return rows


def fit_per_kind(dev: list[dict]) -> dict[str, float]:
    by_kind = defaultdict(list)
    for r in dev:
        if r["valid"]:
            by_kind[r["kind"]].append(r)
    return {k: fit_temperature(v) for k, v in by_kind.items()}


def _scored(rows: list[dict], temps: dict[str, float] | None) -> list[dict]:
    out = []
    for r in rows:
        probs = r["probs"]
        if temps:
            probs = apply_temperature(probs, r["labels"], temps.get(r["kind"], 1.0))
        out.append({**r, "probs": probs})
    return out


def _by(rows: list[dict], field: str) -> dict:
    """Accuracy, ECE and Brier per value of `field` (kind, or the source family of the record)."""
    groups = defaultdict(list)
    for r in rows:
        groups[r.get(field) or "unknown"].append(r)
    out = {}
    for key, v in sorted(groups.items()):
        valid = [r for r in v if r["valid"]]
        out[key] = {
            "n": len(v),
            "accuracy": sum(1 for r in valid if max(r["probs"], key=r["probs"].get) == r["gold"]) / len(v),
            "ece": ece(valid) if valid else 0.0,
            "brier": sum(brier(r["probs"], r["labels"], r["gold"]) for r in valid) / len(valid) if valid else 0.0,
        }
    return out


def _score_metrics(rows: list[dict]) -> dict | None:
    """For score decisions whose option keys are numbers: how far the argmax and the
    probability-weighted expected score sit from the gold bucket. Exact-bucket accuracy
    undersells an ordinal task where neighbouring buckets are near-ties for annotators too."""
    try:
        pairs = [({k: float(v) for k, v in r["answer_key_by_label"].items()}, r) for r in rows]
    except (TypeError, ValueError):
        return None
    abs_err, within_one, exp_err = [], 0, []
    for keys, r in pairs:
        gold = keys[r["gold"]]
        pred = keys[max(r["probs"], key=r["probs"].get)]
        abs_err.append(abs(pred - gold))
        within_one += abs(pred - gold) <= 1
        exp_err.append(abs(sum(keys[l] * p for l, p in r["probs"].items() if l in keys) - gold))
    n = len(pairs)
    return {"n": n, "within_one": within_one / n, "mae_argmax": sum(abs_err) / n, "mae_expected": sum(exp_err) / n}


def summarize(rows: list[dict]) -> dict:
    rows = [{"kind": "choice", "valid": True, **r} for r in rows]
    valid = [r for r in rows if r["valid"]]
    correct = [r for r in valid if max(r["probs"], key=r["probs"].get) == r["gold"]]
    summary = {
        "n": len(rows),
        "valid_rate": len(valid) / len(rows) if rows else 0.0,
        "accuracy": len(correct) / len(rows) if rows else 0.0,
        "mean_confidence": sum(max(r["probs"].values()) for r in valid) / len(valid) if valid else 0.0,
        "ece": ece(valid) if valid else 0.0,
        "brier": sum(brier(r["probs"], r["labels"], r["gold"]) for r in valid) / len(valid) if valid else 0.0,
    }
    summary["by_kind"] = _by(rows, "kind")
    scores = [r for r in valid if r["kind"] == "score" and r.get("answer_key_by_label")]
    if scores:
        summary["score"] = _score_metrics(scores)
    if any(r.get("family") for r in rows):
        summary["by_family"] = _by(rows, "family")
    groups = defaultdict(list)
    for r in valid:
        if r.get("permutation_group") and r.get("answer_key_by_label"):
            groups[r["permutation_group"]].append(r["answer_key_by_label"][max(r["probs"], key=r["probs"].get)])
    multi = {g: keys for g, keys in groups.items() if len(keys) > 1}
    if multi:
        summary["permutation_consistency"] = {
            "groups": len(multi),
            "consistent_rate": sum(1 for keys in multi.values() if len(set(keys)) == 1) / len(multi),
        }
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--calibrate", type=Path, help="dev results.jsonl to fit per-kind temperatures on")
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args(argv)
    rows = load(args.results)
    report = {"results": str(args.results), "raw": summarize(rows)}
    if args.calibrate:
        temps = fit_per_kind(load(args.calibrate))
        report["temperatures"] = temps
        report["calibrated"] = summarize(_scored(rows, temps))
    json.dump(report, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
