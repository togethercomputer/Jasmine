"""Re-run the dataset checks on a built directory and print the report.

    python scripts/validate_dataset.py data/v1
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing

import json
from pathlib import Path
import sys

from qdm.data.validate import validate_dataset


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 1:
        print(__doc__)
        return 2
    report = validate_dataset(Path(argv[0]))
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
