"""Data layer: pinned public sources, converters into decision records, synthetic generators,
and the build/validate pipeline that writes train/dev/test-frame splits.

Everything in this package works on plain dicts and the standard library. Only
`scripts/fetch_sources.py` and `qdm/data/render.py` import third-party packages, and only
when they run.
"""
