"""Record cluster events that explain a preempted run, from inside the cluster, onto the volume.

Kubernetes keeps events for about an hour. A training run on preemptible nodes lasts longer, and
the facts worth keeping are exactly those events: when a node was told it would be reclaimed, when
it left, when its replacement joined, when the pod was killed and where the next one landed.
Runs as a small Deployment (k8s/15-events-recorder.yaml) with a read-only ServiceAccount and
appends one JSON line per event to /work/cluster-events.jsonl. Standard library only.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import ssl
import sys
import time
import urllib.request

SA = Path("/var/run/secrets/kubernetes.io/serviceaccount")
API = "https://kubernetes.default.svc"
NAMESPACE = os.environ.get("WATCH_NAMESPACE", "qdm")


def keep(ev: dict) -> bool:
    """Node lifecycle anywhere, and everything in our namespace."""
    obj = ev.get("involvedObject", {})
    return obj.get("kind") == "Node" or ev.get("metadata", {}).get("namespace") == NAMESPACE


def row(ev: dict) -> dict:
    obj = ev.get("involvedObject", {})
    return {"t": ev.get("lastTimestamp") or ev.get("eventTime") or ev.get("firstTimestamp"), "reason": ev.get("reason"),
            "type": ev.get("type"), "kind": obj.get("kind"), "name": obj.get("name"), "namespace": obj.get("namespace"),
            "message": (ev.get("message") or "")[:400], "count": ev.get("count"), "uid": ev.get("metadata", {}).get("uid"),
            "rv": ev.get("metadata", {}).get("resourceVersion")}


def watch(out: Path) -> None:
    ctx = ssl.create_default_context(cafile=str(SA / "ca.crt"))
    seen: set[tuple] = set()
    while True:
        try:
            req = urllib.request.Request(f"{API}/api/v1/events?watch=1&timeoutSeconds=300",
                                         headers={"Authorization": "Bearer " + (SA / "token").read_text().strip()})
            with urllib.request.urlopen(req, context=ctx, timeout=330) as resp, out.open("a") as f:
                for line in resp:
                    ev = json.loads(line).get("object", {})
                    key = (ev.get("metadata", {}).get("uid"), ev.get("count"))
                    if not keep(ev) or key in seen:
                        continue
                    seen.add(key)
                    f.write(json.dumps(row(ev)) + "\n")
                    f.flush()
        except Exception as exc:  # noqa: BLE001 - the recorder must outlive API hiccups and node moves
            print(f"watch restarted: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(5)


if __name__ == "__main__":
    watch(Path(sys.argv[1] if len(sys.argv) > 1 else "/work/cluster-events.jsonl"))
