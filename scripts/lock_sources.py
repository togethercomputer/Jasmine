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

from qdm.data.sources import LOCK_PATH, load_lock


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
        sha = api.dataset_info(src["repo"]).sha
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
