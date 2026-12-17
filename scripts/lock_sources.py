"""Pin every source in sources.lock.json to its current Hugging Face commit sha.

    python scripts/lock_sources.py            # pin entries whose revision is null
    python scripts/lock_sources.py --refresh  # re-pin everything to the latest sha

Needs network access to huggingface.co and the `huggingface_hub` package (installed with
the `data` extra). Commit the rewritten lock file; builders refuse unpinned sources.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing

import argparse
import json
import sys

from qdm.data.sources import LOCK_PATH, load_lock, loader


def github_head_sha(entry: dict) -> str:
    import json as _json
    import urllib.request
    g = entry["github"]
    url = f"https://api.github.com/repos/{g['owner']}/{g['repo']}/commits?path={g['path']}&per_page=1"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "quality-decision-model"}), timeout=60) as r:
        return _json.load(r)[0]["sha"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args(argv)
    from huggingface_hub import HfApi  # imported here so the rest of the package stays stdlib-only

    api = HfApi()
    lock = load_lock()
    changed = 0
    for name, src in lock["sources"].items():
        if src.get("revision") and not args.refresh:
            continue
        sha = github_head_sha(src) if loader(src) == "github_csv" else api.dataset_info(src["repo"]).sha
        print(f"{name}: {src['repo']} @ {sha}")
        src["revision"] = sha
        changed += 1
    tok = lock["tokenizer"]
    if not tok.get("revision") or args.refresh:
        tok["revision"] = api.model_info(tok["repo"]).sha
        print(f"tokenizer: {tok['repo']} @ {tok['revision']}")
        changed += 1
    LOCK_PATH.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n")
    print(f"pinned {changed} entries -> {LOCK_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
