"""Summarize a run's timeline: what each pod did, what each interruption cost, and nothing that
identifies the cluster.

    python scripts/run_timeline.py runs/jasmine-1-4b/events.jsonl \
        --cluster-events runs/jasmine-1-4b/cluster-events.jsonl --output runs/jasmine-1-4b/timeline.json

Input is the trainer's events.jsonl (pod_start, env_ready, tokenized, train_begin, first_step,
step, checkpoint, watchdog, incomplete_checkpoint, train_end, done) and, optionally, the cluster
events saved by scripts/record_events.py. Output is safe to commit and publish: pods and nodes are
renamed pod-1.., node-A.., and no addresses, volume names or raw event messages are kept.

Per pod: when it started, how long the environment, tokenization and first step took, where it
resumed, how far it got, and why it ended: completed, node reclaimed (a preemption notice on its
node), out of memory (a kernel OOM kill on its node), stall watchdog or stalled (silent for ten
minutes or more before its replacement started), pod deleted, failed before training, or
interrupted when nothing explains it. Totals: wall clock, training time, start-up overhead,
steps redone after resumes, and the share of wall clock that was productive.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import string
import sys

RECLAIM_REASONS = ("TogetherPreemptionNotified",)
RECLAIM_WINDOW = 420  # a pod's last sign of life must fall within this many seconds of the notice on its node
OOM_WINDOW = 120      # the trainer logs every 50 steps, so its last line is at most a minute before the kernel's kill
STALL_GAP = 600       # silent for this long before its replacement started: the pod was alive and not training


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text().split("\n"):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a line cut short by a kill
    return rows


def _iso_to_ts(value: str | None) -> float | None:
    if not value:
        return None
    from datetime import datetime, timezone
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()
    except ValueError:
        return None


def summarize(events: list[dict], cluster_events: list[dict] | None = None) -> dict:
    events = sorted((e for e in events if "ts" in e), key=lambda e: e["ts"])
    pods: list[dict] = []
    by_name: dict[str, dict] = {}
    nodes: dict[str, str] = {}
    seen = set()
    for e in events:
        key = (e.get("event"), e.get("pod"), e.get("step"), round(e["ts"]))
        if key in seen:  # the shell and the trainer can both write a line for the same moment
            continue
        seen.add(key)
        name = e.get("pod") or "unknown"
        if name not in by_name:
            node = e.get("node") or "unknown"
            nodes.setdefault(node, "node-" + string.ascii_uppercase[len(nodes) % 26])
            by_name[name] = {"pod": f"pod-{len(pods) + 1}", "node": nodes[node], "_node": node, "_name": name, "start_ts": e["ts"], "start": e.get("t"),
                             "launch": e.get("launch"), "checkpoints": 0, "end": "interrupted"}
            pods.append(by_name[name])
        p = by_name[name]
        p["last_ts"] = e["ts"]
        kind = e.get("event")
        if kind == "env_ready":
            p["environment"], p["environment_seconds"] = e.get("env"), e.get("seconds")
        elif kind == "tokenized":
            p["tokenize_seconds"] = e.get("seconds")
            p["resumed_from_step"] = int(e["resume_from"].split("-")[-1]) if e.get("resume_from") else 0
        elif kind == "incomplete_checkpoint":
            p["skipped_incomplete_checkpoints"] = len(e.get("skipped", []))
        elif kind == "first_step":
            p["first_step"], p["first_step_ts"] = e.get("step"), e["ts"]
            p["startup_seconds"] = round(e["ts"] - p["start_ts"])
        elif kind in ("step", "checkpoint", "train_end"):
            p["last_step"], p["last_step_ts"] = e.get("step"), e["ts"]
            if kind == "checkpoint":
                p["checkpoints"] += 1
                p["last_checkpoint"] = e.get("step")
            if e.get("rss_gb") is not None:
                p.setdefault("_rss", []).append((e["step"], e["rss_gb"]))
        elif kind == "watchdog":
            p["end"] = "stall watchdog"
        elif kind == "done":
            p["end"] = "completed"
        elif kind == "exported_r2":
            p["exported_to_object_storage"] = True

    cluster_events = cluster_events or []
    notices = [(_iso_to_ts(c.get("t")), c.get("name")) for c in cluster_events if c.get("reason") in RECLAIM_REASONS]
    ooms = [(_iso_to_ts(c.get("t")), c.get("name")) for c in cluster_events if c.get("kind") == "Node" and c.get("reason") == "OOMKilling"]
    deleted = {c.get("name") for c in cluster_events if c.get("kind") == "Pod" and c.get("reason") == "Killing"}

    def near(marks, p, window):
        # on this pod's node, after it started, and close to its last sign of life
        return any(ts and node == p["_node"] and ts >= p["start_ts"] and abs(ts - p["last_ts"]) <= window for ts, node in marks)

    out_pods = []
    for i, p in enumerate(pods):
        if p["end"] == "interrupted":
            nxt_start = pods[i + 1]["start_ts"] if i + 1 < len(pods) else None
            if near(notices, p, RECLAIM_WINDOW):
                p["end"] = "node reclaimed"
            elif near(ooms, p, OOM_WINDOW):
                p["end"] = "out of memory"
            elif "first_step" in p and nxt_start and nxt_start - p["last_ts"] >= STALL_GAP:
                p["end"] = "stalled"
            elif p["_name"] in deleted:
                p["end"] = "pod deleted"
            elif "first_step" not in p:
                p["end"] = "failed before training"
        row = {k: v for k, v in p.items() if not k.startswith("_") and not k.endswith("_ts") and v is not None}
        if "first_step_ts" in p and "last_step_ts" in p:
            row["train_seconds"] = round(p["last_step_ts"] - p["first_step_ts"])
            row["steps_trained"] = p["last_step"] - p["first_step"] + 1
        rss = p.get("_rss") or []
        if len(rss) >= 3 and rss[-1][0] > rss[1][0]:
            row["rank0_rss_gb"] = {"first": rss[1][1], "last": rss[-1][1],
                                   "mb_per_step": round((rss[-1][1] - rss[1][1]) * 1024 / (rss[-1][0] - rss[1][0]), 2)}
        if i + 1 < len(pods):
            nxt = pods[i + 1]
            row["seconds_until_next_pod"] = round(nxt["start_ts"] - p["last_ts"])
            resumed = next((q for q in pods[i + 1:] if "first_step" in q), None)  # the next pod that actually trained
            if "last_step" in p and resumed:
                row["steps_redone_after"] = max(0, p["last_step"] - (resumed["first_step"] - 1))
        out_pods.append(row)

    trained = [r for r in out_pods if "train_seconds" in r]
    wall = round(pods[-1]["last_ts"] - pods[0]["start_ts"]) if pods else 0
    train = sum(r["train_seconds"] for r in trained)
    final_step = max((r.get("last_step", 0) for r in out_pods), default=0)
    redone = sum(r.get("steps_redone_after", 0) for r in out_pods)
    rate = sum(r["steps_trained"] for r in trained) / train if train else 0.0
    productive = (final_step / rate) if rate else 0.0  # time the surviving steps took at the run's own step rate
    ends: dict[str, int] = {}
    for r in out_pods[:-1] if out_pods and out_pods[-1]["end"] == "completed" else out_pods:
        ends[r["end"]] = ends.get(r["end"], 0) + 1
    return {
        "pods": out_pods,
        "totals": {
            "pods": len(out_pods), "nodes_used": len(nodes), "completed": bool(out_pods and out_pods[-1]["end"] == "completed"),
            "final_step": final_step, "wall_seconds": wall, "train_seconds": train,
            "startup_seconds": sum(r.get("startup_seconds", 0) for r in out_pods),
            "steps_redone": redone, "steps_per_second": round(rate, 3),
            "productive_fraction": round(min(1.0, productive / wall), 3) if wall else 0.0,
            "interruptions": ends,
        },
    }


def load(run_dir: Path) -> dict | None:
    """The summary for a run directory, or None without events. Cluster events are read from the run
    directory (after `k8s/run.sh pull`) or from the volume root (in the cluster), whichever exists."""
    events = run_dir / "events.jsonl"
    if not events.is_file():
        return None
    cluster = next((c for c in (run_dir / "cluster-events.jsonl", run_dir.parent.parent / "cluster-events.jsonl") if c.is_file()), None)
    return summarize(read_jsonl(events), read_jsonl(cluster) if cluster else None)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("events", type=Path)
    parser.add_argument("--cluster-events", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    cluster = read_jsonl(args.cluster_events) if args.cluster_events and args.cluster_events.is_file() else None
    summary = summarize(read_jsonl(args.events), cluster)
    text = json.dumps(summary, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(json.dumps(summary["totals"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
