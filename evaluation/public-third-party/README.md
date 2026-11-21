# tev1 public third-party Jev suites

`inputs.json` (2,087 frozen decisions: phishing 2,000, tool_risk 60, ticket_routing 27) and
`jev.jsonl` (Jev 1.13's saved answers with probabilities) come from togethercomputer/tev1,
`evaluation/public-third-party`, commit `1dde7782382c9f49d627153759b8d1deab426ce0` (MIT).
They are not committed here; `python scripts/paired_jev.py fetch evaluation/public-third-party`
downloads them at that commit and verifies the sha256 pins in `scripts/paired_jev.py`.
`manifest.json` is tev1's own provenance record (source repos and commits, method).

Run the comparison with `k8s/run.sh serve && k8s/run.sh compare qdm-4b-v0`; the result lands in
`outputs/<run>/paired-jev/` (README.md, report.json, results.jsonl).
