# quality-decision-model

A Jev-style **quality decision model**: give it a `state` and a typed question, get back one
option with a calibrated probability, no prose. This repo is everything except the GPUs:
pinned data sources, offline builders for seven decision families, a LoRA trainer that runs
on your own cards or as a Together job, a local and endpoint evaluator, calibration, a
serving script, and the frozen-test annotation workflow. All of it is exercised end to end
on CPU with a toy model in CI.

## Status

| Piece | State | Needs |
|---|---|---|
| Decision contract (`qdm/contract.py`), byte-compatible with Together's open Tev1 | done, tested | |
| Public-source converters: HelpSteer2, hh-rlhf, UltraFeedback, XSum factuality, MultiNLI, BoolQ, Banking77 | done, tested on fixtures | `scripts/lock_sources.py` + `fetch_sources.py` once, with huggingface.co reachable |
| Synthetic rule-labeled families: policies with missing facts, checkable constraints, tool-call defects | done, deterministic | |
| Adversarial augmentation: injection, permutation, distractors | done | |
| Build → validate → render pipeline with manifests and split isolation | done, runs offline | tokenizer download for the token audit |
| LoRA trainer with completion-only loss (`train/train_lora.py`) and Together launcher | done; first 4B run trained on 8×H100 (`runs/qdm-4b-v0/run.json`) | |
| Evaluator (local logits or any OpenAI-compatible endpoint), calibration, report | done, tested | |
| vLLM serving script, client | done | serving the merged model on the PVC (`k8s/run.sh serve`) |
| Kubernetes stages (`k8s/`): data, train, eval Jobs on one PVC, vLLM Deployment, driver script | done; data, train and eval ran end to end on Together Cloud | |
| Frozen human test: sampler, annotation guide, label importer with agreement | done | two annotators, ~2–3k items |
| RL for calibrated decisions (stage 3) | deliberately not started | an outcome signal that is not a per-example label |

### First run: `qdm-4b-v0` (Qwen3.5-4B, LoRA r16, 2 epochs, 8×H100; about 4.7 h of 8-GPU training over 6 h of wall clock with four preemptions)

Held-out `test_frame` (4,360 decisions; model-labeled sources, not the frozen human set),
after per-kind temperature scaling fitted on dev. Full numbers: `outputs/qdm-4b-v0/report.json`.

| Family | n | Accuracy | ECE raw → calibrated | Brier |
|---|---:|---:|---:|---:|
| policy_routing (synthetic, possible-worlds) | 970 | 0.979 | 0.015 → 0.006 | 0.031 |
| criterion_check (MultiNLI, BoolQ, synthetic constraints) | 880 | 0.948 | 0.033 → 0.013 | 0.077 |
| tool_call (synthetic defects) | 437 | 1.000 | 0.000 → 0.000 | 0.000 |
| faithfulness (XSum) | 573 | 0.885 | 0.070 → 0.023 | 0.176 |
| pairwise_preference (hh-rlhf, UltraFeedback) | 1,188 | 0.690 | 0.148 → 0.049 | 0.392 |
| rubric_score (HelpSteer2, 0–4) | 312 | 0.407 exact, 0.865 within one | 0.253 → 0.050 | 0.686 |
| **all** | 4,360 | 0.843 | 0.077 → 0.022 | 0.201 |

Reading it: the model is confidently right on checkable decisions and honestly uncertain on
taste (pairwise preference sits near the human agreement ceiling of those sources; rubric scores
land within one bucket 87% of the time). Temperatures of 1.6–2.6 say the raw model is
over-confident, which is the expected SFT outcome; calibration fixes it to ECE 0.02. The
synthetic families are saturated and should be made harder or down-weighted in the next mix.
Training loss 0.138, dev loss 0.270 at the end of epoch 2.

### Paired against Jev on tev1's public third-party suites

Same frozen inputs and Jev 1.13 answers that tev1 published (`evaluation/public-third-party`),
our model served by vLLM through the same letter-under-regex wrapper. Full report:
`outputs/qdm-4b-v0/paired-jev/README.md`.

| Suite | N | Ours | Jev | Δ | McNemar p | tev1's Qwen 4B |
|---|---:|---:|---:|---:|---:|---:|
| phishing | 2,000 | 56.9% | 62.9% | −6.0 pp | 3e−8 | 50.6% |
| tool_risk | 60 | 90.0% | 93.3% | −3.3 pp | 0.63 | 93.3% |
| ticket_routing | 27 | 100% | 100% | 0 | 1 | 96.3% |

Phishing recall 15.2% vs Jev's 42.7% (tev1's Qwen: 1.3%); false positives 1.4% vs 16.8%.
Jev is better calibrated on phishing (ECE 0.15 vs our 0.27 after temperature) and tied
elsewhere. Reading: routing is at ceiling for both; tool risk is within noise at n=60; the real
gap is phishing, a family our data mix does not contain, where Jev trades four times the recall
for twelve times the false-positive rate. Nothing in these suites was used for training or tuning.

What is still a judgment call, not code: which decision families matter most for your
product (the budgets in `configs/data-mix.json` are a proposal), and whether probabilities are
a v1 requirement. Both are listed in `docs/05-cost-and-timeline.md`.

## Quick start

```bash
pip install -e ".[data,train]"
python -m unittest discover -s tests -t .           # 42 offline tests
python scripts/smoke_e2e.py --workdir /tmp/qdm-smoke   # full pipeline on CPU, toy model, ~1 min
```

Then follow `docs/06-runbook.md`: lock and fetch sources, build `data/v1`, freeze the test
set, train (`make train` or `train/train_together.py --launch`), evaluate, calibrate, serve.

## Why this shape

Together's Tev1-4B-experimental showed the recipe works: a $17 LoRA on Qwen3.5-4B returning
one letter under a regex constraint, 88% on its dev set. It also
showed the gap: trained on classification data, it tied Jev on routing and tool risk but got
50.6% vs 62.9% on phishing with 1.3% recall, and its logprobs are uncalibrated. This repo
keeps Tev1's prompt bytes so its data, endpoints, and comparisons still work, and adds the
three things a quality judge needs: quality-judging data, calibrated probabilities, and a
fresh human-labeled test. The plan and the reasoning are in `docs/01` through `05`.

## Layout

| Path | What |
|---|---|
| `docs/01-05` | contract, data recipe, training and calibration, evaluation, cost and timeline |
| `docs/06-runbook.md` | every command from clone to served model |
| `docs/annotation-guide.md` | instructions for the frozen test's annotators |
| `sources.lock.json` | pinned public sources with licenses; `scripts/lock_sources.py` fills revisions |
| `configs/data-mix.json` | per-source budgets, dev ratio, augmentation fractions |
| `configs/sft-qwen3.5-{4b,9b}.json` | training settings shared by the local trainer and the Together launcher |
| `qdm/contract.py`, `probs.py`, `calibration.py` | record validation and rendering; logprobs → distribution; temperature scaling and metrics |
| `qdm/data/` | converters, synthetic generators, augmentation, build, validate, render |
| `qdm/evaluate.py`, `calibrate.py`, `report.py`, `client.py` | evaluation runners, temperature fitting, metrics report, endpoint client |
| `train/train_lora.py`, `train/train_together.py` | local LoRA SFT; Together fine-tuning job |
| `scripts/` | lock, fetch, build, validate, sample test frame, import labels, smoke e2e |
| `serve/` | vLLM launch script and serving notes |
| `k8s/` | namespace + PVC, data/train/eval Jobs, vLLM Deployment + Service, `run.sh` driver |
| `schemas/`, `examples/` | record schema; score, noul, and pairwise example records |
| `tests/` | contract, probabilities, calibration, report, data layer, trainer masking, endpoint client |

## Sources

- Tev1 recipe, run record, paired Jev rerun: https://github.com/togethercomputer/tev1
- Tev1 weights: https://huggingface.co/togethercomputer/Tev1-4B-experimental
- Together's write-up: https://www.together.ai/blog/how-to-train-your-own-jev
- Jev overviews (third-party; TypeSafe has not published architecture, weights, or a paper):
  https://www.datacamp.com/blog/system-one-models-jev ·
  https://www.firecrawl.dev/blog/what-is-jev ·
  https://www.analyticsvidhya.com/blog/2026/10/jev-vs-llm-as-a-judge-evals/ ·
  https://amplitude.com/blog/jev-analysis

## Credentials and cluster-specific values

Nothing in this repository holds a credential or identifies a cluster. You supply your own:

- **Cluster access.** `export KUBECONFIG=...`; kubeconfig file names are gitignored.
- **Storage.** `PV=<your retained volume> k8s/run.sh setup`, or omit `PV` for a dynamically provisioned claim.
- **Secrets.** `k8s/run.sh setup` creates them in your cluster from environment variables and never writes
  them to disk here: `HF_TOKEN` for gated models, and `R2_ENDPOINT`, `R2_BUCKET`, `AWS_ACCESS_KEY_ID`,
  `AWS_SECRET_ACCESS_KEY` for the bucket final weights are copied to.
- **Run records.** What is committed under `runs/` and `outputs/` is metrics, settings and sanitized timelines.

`tests/test_repo_hygiene.py` fails the suite if a tracked file contains a private key, a token, a kubeconfig
field, a node or volume name, a private address or an account endpoint.

## License

MIT for code and original documentation. Third-party datasets and model weights referenced
here keep their own terms; see `sources.lock.json`.
