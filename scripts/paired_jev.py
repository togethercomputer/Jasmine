"""Paired comparison against Jev on tev1's public third-party suites.

tev1 (togethercomputer/tev1, evaluation/public-third-party) froze 2,087 decisions from three
public Jev benchmarks (phishing 2,000, tool_risk 60, ticket_routing 27) and ran both its Qwen
model and Jev 1.13 on them. We reuse the frozen inputs and Jev's saved answers, run our model
through the same letter-under-regex wrapper, and score both sides with tev1's metrics.

    python scripts/paired_jev.py fetch   evaluation/public-third-party          # pinned download + sha256
    python scripts/paired_jev.py convert evaluation/public-third-party/inputs.json records.jsonl
    python -m qdm.evaluate --provider endpoint --base-url http://host:8000/v1 --model qdm-4b-v0 \
        --records records.jsonl --output paired-jev
    python scripts/paired_jev.py analyze paired-jev/results.jsonl evaluation/public-third-party \
        --temperatures outputs/qdm-4b-v0/temperatures.json --output paired-jev

Protocol (unchanged from tev1): primary decision only; exact source states, instructions,
criteria, labels and option order; no tuning, no few-shot, no truncation; one scored pass.
What tev1 did not report and this adds: calibration (ECE, Brier) for both sides, because Jev
returns probabilities too, and our side with and without the dev-fitted temperatures.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdm.calibration import apply_temperature, brier, ece  # noqa: E402
from qdm.data.records import read_jsonl  # noqa: E402

TEV1_COMMIT = "1dde7782382c9f49d627153759b8d1deab426ce0"
TEV1_FILES = {
    "inputs.json": "b6eabb350c5636cdb9922750a54dd2be1ccbc7a3f197629519eb8de963de36d7",
    "jev.jsonl": "b5b6b3c73b87c6c933c4675f1dba90633ac2b6a11833a8ac412dabaabdb0575b",
}
SUITES = ("phishing", "tool_risk", "ticket_routing")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name, digest in TEV1_FILES.items():
        path = dest / name
        if path.exists() and sha256(path) == digest:
            print(f"{name}: cached")
            continue
        url = f"https://raw.githubusercontent.com/togethercomputer/tev1/{TEV1_COMMIT}/evaluation/public-third-party/{name}"
        with urllib.request.urlopen(url, timeout=120) as resp:
            path.write_bytes(resp.read())
        got = sha256(path)
        if got != digest:
            raise SystemExit(f"{name}: sha256 {got} != pinned {digest}")
        print(f"{name}: fetched and verified")


def convert(inputs: Path, out: Path) -> int:
    """tev1 rows {suite, id, task{state, question, options}, gold} -> our decision records."""
    rows = json.loads(inputs.read_text())
    with out.open("w") as f:
        for r in rows:
            task = r["task"]
            f.write(json.dumps({
                "id": r["id"], "kind": "choice", "family": r["suite"], "label_tier": "external",
                "state": task["state"], "question": task["question"], "options": task["options"],
                "answer_key": r["gold"],
            }, ensure_ascii=True) + "\n")
    return len(rows)


def wilson(k: int, n: int) -> list[float]:
    if not n:
        return [0.0, 0.0]
    z = 1.95996398454
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [mid - half, mid + half]


def mcnemar_exact(a: int, b: int) -> float:
    n = a + b
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)


def side_rows(results: list[dict], ref: dict) -> dict[str, dict]:
    """Normalize one side's rows to {id: {ok, prediction(key), correct, probs_by_key, latency_ms}}."""
    out = {}
    for r in results:
        item = ref[r["id"]]
        keys = [o["key"] for o in item["task"]["options"]]
        if "answer_key_by_label" in r:  # our evaluator's results.jsonl
            by_label = r["answer_key_by_label"]
            ok = bool(r.get("valid")) and r.get("pred") in by_label
            pred = by_label[r["pred"]] if ok else None
            probs = {by_label[l]: p for l, p in r["probs"].items()} if ok else None
            latency = r.get("latency_ms")
        else:  # tev1's jev.jsonl
            ok = bool(r.get("ok"))
            pred = r.get("prediction") if ok else None
            probs = r["response"]["answers"]["decision"].get("probabilities") if ok else None
            latency = r.get("elapsed_ms")
        out[r["id"]] = {"ok": ok, "prediction": pred, "correct": ok and pred == item["gold"],
                        "probs": {k: float(probs.get(k, 0.0)) for k in keys} if probs else None,
                        "latency_ms": latency}
    return out


def metrics(ids: list[str], side: dict[str, dict], ref: dict) -> dict:
    rows = [side.get(i, {"ok": False, "correct": False}) for i in ids]
    good = [r for r in rows if r["ok"]]
    n, k = len(rows), sum(bool(r["correct"]) for r in rows)
    labels = sorted({ref[i]["gold"] for i in ids})
    f1 = []
    for label in labels:
        tp = sum(r["ok"] and r["prediction"] == label and ref[i]["gold"] == label for i, r in zip(ids, rows))
        fp = sum(r["ok"] and r["prediction"] == label and ref[i]["gold"] != label for i, r in zip(ids, rows))
        fn = sum(ref[i]["gold"] == label and (not r["ok"] or r["prediction"] != label) for i, r in zip(ids, rows))
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    cal = [{"probs": r["probs"], "labels": list(r["probs"]), "gold": ref[i]["gold"]}
           for i, r in zip(ids, rows) if r["ok"] and r["probs"]]
    out = {"n": n, "correct": k, "accuracy": k / n if n else 0.0, "wilson95": wilson(k, n),
           "macro_f1": sum(f1) / len(f1) if f1 else 0.0, "errors": n - len(good),
           "median_ms": statistics.median(r["latency_ms"] for r in good if r["latency_ms"] is not None) if good else None}
    if cal:
        out["ece"] = ece(cal)
        out["brier"] = sum(brier(c["probs"], c["labels"], c["gold"]) for c in cal) / len(cal)
        out["mean_confidence"] = sum(max(c["probs"].values()) for c in cal) / len(cal)
    return out


def with_temperature(side: dict[str, dict], temperature: float) -> dict[str, dict]:
    out = {}
    for i, r in side.items():
        if r["ok"] and r["probs"]:
            keys = list(r["probs"])
            probs = apply_temperature(r["probs"], keys, temperature)
            out[i] = {**r, "probs": probs, "prediction": max(probs, key=probs.get)}
        else:
            out[i] = r
    return out


def analyze(results: Path, bench: Path, temperatures: Path | None, out: Path, model_name: str) -> dict:
    rows = json.loads((bench / "inputs.json").read_text())
    ref = {r["id"]: r for r in rows}
    jev_raw = [json.loads(l) for l in (bench / "jev.jsonl").read_text().splitlines() if l.strip()]
    jev_ok = {r["id"]: r for r in jev_raw if r.get("ok")}
    jev = side_rows(list({**{r["id"]: r for r in jev_raw}, **jev_ok}.values()), ref)
    ours_raw = list(read_jsonl(results))
    ours = side_rows(ours_raw, ref)
    missing = set(ref) - set(ours)
    sides = {"ours": ours, "jev": jev}
    temp = None
    if temperatures:
        temp = json.loads(temperatures.read_text())["temperatures"].get("choice")
        sides["ours_calibrated"] = with_temperature(ours, temp)
    report = {
        "protocol": "tev1 evaluation/public-third-party, primary decision only, same states/instructions/options/order; "
                    "our model: letter under regex, temperature 0, max_tokens 8, thinking off; Jev: tev1's saved jev-1.13 answers.",
        "tev1_commit": TEV1_COMMIT, "inputs_sha256": sha256(bench / "inputs.json"), "jev_sha256": sha256(bench / "jev.jsonl"),
        "models": {"ours": model_name, "jev": sorted({r["response"]["model"] for r in jev_ok.values()})},
        "attempts": {"ours": {"attempts": len(ours_raw), "failed": sum(1 for r in ours.values() if not r["ok"]), "missing": len(missing)},
                     "jev": {"attempts": len(jev_raw), "failed": sum(1 for r in jev_raw if not r.get("ok"))}},
        "choice_temperature": temp, "suites": {},
    }
    for suite in SUITES:
        ids = [r["id"] for r in rows if r["suite"] == suite]
        s = {name: metrics(ids, side, ref) for name, side in sides.items()}
        a = sum(ours.get(i, {}).get("correct", False) and not jev.get(i, {}).get("correct", False) for i in ids)
        b = sum(jev.get(i, {}).get("correct", False) and not ours.get(i, {}).get("correct", False) for i in ids)
        s["paired"] = {"ours_only_correct": a, "jev_only_correct": b, "mcnemar_exact_p": mcnemar_exact(a, b)}
        if suite == "phishing":
            pos = [i for i in ids if ref[i]["gold"] == "phishing"]
            neg = [i for i in ids if ref[i]["gold"] == "legitimate"]
            for name, side in sides.items():
                s[name]["phishing_recall"] = sum(side.get(i, {}).get("prediction") == "phishing" for i in pos) / len(pos)
                s[name]["false_positive_rate"] = sum(side.get(i, {}).get("prediction") == "phishing" for i in neg) / len(neg)
                s[name]["predicted"] = dict(Counter(side.get(i, {}).get("prediction") for i in ids))
        if suite == "tool_risk":
            s["by_difficulty"] = {d: {name: metrics([i for i in ids if ref[i].get("difficulty") == d], side, ref)
                                      for name, side in sides.items()}
                                  for d in sorted({ref[i].get("difficulty") for i in ids} - {None})}
        report["suites"][suite] = s
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "README.md").write_text(render(report))
    return report


def render(report: dict) -> str:
    md = [f"# Paired comparison against Jev on tev1's public third-party suites\n",
          f"Ours: `{report['models']['ours']}`. Jev: `{', '.join(report['models']['jev'])}` (tev1's saved run). "
          f"tev1 commit `{report['tev1_commit'][:12]}`, inputs sha256 `{report['inputs_sha256'][:12]}`.\n",
          "| Suite | N | Ours | Jev | Difference | Ours only / Jev only | McNemar p |", "|---|---:|---:|---:|---:|---:|---:|"]
    for suite, s in report["suites"].items():
        o, j, p = s["ours"], s["jev"], s["paired"]
        md.append(f"| {suite} | {o['n']} | {o['correct']}/{o['n']} ({100 * o['accuracy']:.1f}%) | {j['correct']}/{j['n']} "
                  f"({100 * j['accuracy']:.1f}%) | {100 * (o['accuracy'] - j['accuracy']):+.1f} pp | "
                  f"{p['ours_only_correct']} / {p['jev_only_correct']} | {p['mcnemar_exact_p']:.3g} |")
    md += ["", "Calibration of the probabilities each side returned (ECE over 10 bins, multi-class Brier):", "",
           "| Suite | Ours ECE | Ours Brier | Ours ECE (T) | Ours Brier (T) | Jev ECE | Jev Brier |", "|---|---:|---:|---:|---:|---:|---:|"]
    for suite, s in report["suites"].items():
        o, j, c = s["ours"], s["jev"], s.get("ours_calibrated", {})
        f = lambda d, k: f"{d[k]:.3f}" if k in d else "n/a"  # noqa: E731
        md.append(f"| {suite} | {f(o, 'ece')} | {f(o, 'brier')} | {f(c, 'ece')} | {f(c, 'brier')} | {f(j, 'ece')} | {f(j, 'brier')} |")
    ph = report["suites"]["phishing"]
    md += ["", f"Phishing recall: ours {100 * ph['ours']['phishing_recall']:.1f}%, Jev {100 * ph['jev']['phishing_recall']:.1f}%. "
           f"False positive rate: ours {100 * ph['ours']['false_positive_rate']:.1f}%, Jev {100 * ph['jev']['false_positive_rate']:.1f}%."]
    if "by_difficulty" in report["suites"]["tool_risk"]:
        md += ["", "tool_risk by difficulty (ours / Jev):"]
        for d, m in report["suites"]["tool_risk"]["by_difficulty"].items():
            md.append(f"- {d}: {m['ours']['correct']}/{m['ours']['n']} / {m['jev']['correct']}/{m['jev']['n']}")
    md += ["", "Protocol: " + report["protocol"], "",
           "Read with tev1's caveats: phishing is 2,000 synthetic emails with known construction shortcuts; "
           "tool_risk has 60 hand-labelled, partly subjective items; ticket_routing has 27 deliberately clear items. "
           "Jev's answers were collected by tev1 on a different date and provider path, so latency is not comparable. "
           "(T) = our probabilities after the choice temperature fitted on our own dev set, no tuning on these suites.", ""]
    return "\n".join(md)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch"); p.add_argument("dest", type=Path)
    p = sub.add_parser("convert"); p.add_argument("inputs", type=Path); p.add_argument("out", type=Path)
    p = sub.add_parser("analyze")
    p.add_argument("results", type=Path); p.add_argument("bench", type=Path)
    p.add_argument("--temperatures", type=Path); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-name", default="qdm-4b-v0")
    args = parser.parse_args(argv)
    if args.cmd == "fetch":
        fetch(args.dest)
    elif args.cmd == "convert":
        print(f"wrote {convert(args.inputs, args.out)} records to {args.out}")
    else:
        report = analyze(args.results, args.bench, args.temperatures, args.output, args.model_name)
        print((args.output / "README.md").read_text())
        if report["attempts"]["ours"]["missing"] or report["attempts"]["ours"]["failed"]:
            print(f"WARNING: ours missing={report['attempts']['ours']['missing']} failed={report['attempts']['ours']['failed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
