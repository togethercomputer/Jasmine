"""Pull a Hugging Face model snapshot through Together Storage Accelerator into the HF cache layout.

    python scripts/tsa_pull.py Qwen/Qwen3.5-4B --endpoint http://tsa.tsa.svc.cluster.local:18080

Why not `HF_ENDPOINT=<accelerator>` with the stock client: the accelerator's Hugging Face backend
(as of November 2026) answers `/resolve/` requests without an ETag or X-Linked-ETag header, and
huggingface_hub refuses any file it cannot pin to an ETag. The accelerator does serve the Hub's
JSON API and the file bytes, so this script reads the file list (with sizes and content hashes)
from `/api/models/<repo>/revision/<rev>?blobs=true`, downloads each file through the accelerator,
verifies it, and writes the standard cache layout:

    $HF_HOME/hub/models--<org>--<name>/snapshots/<commit>/<files>     and     refs/<rev>

Verification is stricter than the ETag check it replaces: LFS files are checked against the Hub's
sha256, small files against their git blob sha1. transformers then loads the snapshot offline
(HF_HUB_OFFLINE=1) exactly as if huggingface_hub had fetched it. Standard library only.
"""
from __future__ import annotations

import argparse
import pathlib
import re
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

CHUNK = 16 << 20


def api_json(endpoint: str, path: str, opener=urllib.request.urlopen) -> dict:
    with opener(f"{endpoint.rstrip('/')}{path}", timeout=120) as resp:
        return json.load(resp)


def expected_hash(sibling: dict) -> tuple[str, str]:
    """('sha256', hex) for LFS files, ('git-sha1', hex) for regular files."""
    lfs = sibling.get("lfs") or {}
    if lfs.get("sha256"):
        return "sha256", lfs["sha256"]
    return "git-sha1", sibling["blobId"]


def fetch_file(endpoint: str, repo: str, commit: str, sibling: dict, dest: Path, opener=urllib.request.urlopen) -> int:
    """Download one file through the accelerator, verify size and content hash, move into place."""
    name, size = sibling["rfilename"], sibling["size"]
    kind, want = expected_hash(sibling)
    parts = pathlib.PurePosixPath(name).parts
    if not parts or name.startswith("/") or any(part in ("..", "") for part in parts):
        raise RuntimeError(f"refusing file name outside the snapshot: {name!r}")   # the listing is data from the network
    target = dest / name
    if target.is_file() and target.stat().st_size == size:
        return 0  # already present from an earlier, verified pull
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    h = hashlib.sha256() if kind == "sha256" else hashlib.sha1(f"blob {size}\0".encode())
    url = f"{endpoint.rstrip('/')}/{repo}/resolve/{commit}/{urllib.parse.quote(name)}"
    n = 0
    with opener(url, timeout=600) as resp, tmp.open("wb") as f:
        while block := resp.read(CHUNK):
            f.write(block)
            h.update(block)
            n += len(block)
    if n != size or h.hexdigest() != want:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{name}: got {n} bytes {kind}={h.hexdigest()[:16]}, expected {size} bytes {want[:16]}")
    tmp.replace(target)
    return n


def pull(repo: str, revision: str, endpoint: str, cache: Path, workers: int = 8, opener=urllib.request.urlopen) -> dict:
    t0 = time.monotonic()
    info = api_json(endpoint, f"/api/models/{repo}/revision/{urllib.parse.quote(revision, safe='')}?blobs=true", opener)
    commit = info["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError(f"unexpected commit id from the listing: {commit!r}")
    repo_dir = cache / ("models--" + repo.replace("/", "--"))
    dest = repo_dir / "snapshots" / commit
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fetched = list(pool.map(lambda s: fetch_file(endpoint, repo, commit, s, dest, opener), info["siblings"]))
    (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
    ref = repo_dir / "refs" / ("main" if revision == commit else revision.replace("/", "--"))
    if revision != commit or not ref.exists():  # a pinned commit only fills refs/main when nothing else has
        ref.write_text(commit)
    seconds = time.monotonic() - t0
    total = sum(s["size"] for s in info["siblings"])
    return {"repo": repo, "commit": commit, "snapshot": str(dest), "files": len(info["siblings"]), "bytes": total,
            "bytes_fetched": sum(fetched), "seconds": round(seconds, 1), "gb_per_s": round(sum(fetched) / 1e9 / max(seconds, 1e-9), 2)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "http://tsa.tsa.svc.cluster.local:18080"))
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    result = pull(args.repo, args.revision, args.endpoint, args.cache, args.workers)
    print("TSA PULL OK " + json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
