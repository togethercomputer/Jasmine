"""The pinned public sources and how each one maps to a decision family.

`sources.lock.json` at the repo root is the single source of truth for repository ids,
revisions, configs, splits, and license notes. `revision: null` means "not yet pinned";
`scripts/lock_sources.py` resolves the current commit sha for every entry when Hugging Face
is reachable and rewrites the lock. Builders refuse to run on an unpinned lock unless
`--allow-unpinned` is passed, so a reproduced dataset always names exact revisions.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = ROOT / "sources.lock.json"
LOADERS = ("hf_dataset", "github_csv")


def load_lock(path: Path = LOCK_PATH) -> dict:
    lock = json.loads(path.read_text())
    if lock.get("schema") != 1 or not isinstance(lock.get("sources"), dict):
        raise ValueError(f"{path}: unrecognized lock format")
    return lock


def unpinned(lock: dict) -> list[str]:
    return [name for name, s in lock["sources"].items() if not s.get("revision")]


def cache_dir(root: Path = ROOT) -> Path:
    """QDM_CACHE if set (keep it outside the checkout on shared storage), else <root>/.cache/sources."""
    env = os.environ.get("QDM_CACHE")
    return Path(env) / "sources" if env else root / ".cache" / "sources"


def loader(entry: dict) -> str:
    kind = entry.get("loader", "hf_dataset")
    if kind not in LOADERS:
        raise ValueError(f"unknown loader {kind}")
    return kind


def github_raw_url(entry: dict) -> str:
    g = entry["github"]
    return f"https://raw.githubusercontent.com/{g['owner']}/{g['repo']}/{entry['revision']}/{g['path']}"


def source_path(name: str, split: str, root: Path = ROOT) -> Path:
    """Where fetch_sources.py writes a split: one JSONL of raw rows per (source, split)."""
    return cache_dir(root) / name / f"{split}.jsonl"
