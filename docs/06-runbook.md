# 6. Runbook: from a fresh clone to a served, calibrated model

Everything before step 4 runs on a laptop. Step 4 is the only step that needs GPUs (or a
Together fine-tuning job). Every command refuses to overwrite an existing output, so rerunning
a step means choosing a new directory, which keeps the audit trail intact.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[data,train]"           # add ,together for the API path
python -m unittest discover -s tests -t .    # 40+ offline tests
python scripts/smoke_e2e.py --workdir /tmp/qdm-smoke   # whole pipeline on CPU with a toy model
```

## 1. Pin and fetch sources (needs huggingface.co)

```bash
python scripts/lock_sources.py               # writes revisions into sources.lock.json; commit it
python scripts/fetch_sources.py              # .cache/sources/<name>/<split>.jsonl
```

Review `sources.lock.json` licenses before any dataset leaves the machine (doc 2).

## 2. Build and validate the dataset (offline)

```bash
python scripts/build_dataset.py --output data/v1 --strict
python scripts/validate_dataset.py data/v1
python -m qdm.data.render data/v1 --tokenizer Qwen/Qwen3.5-4B --max-seq-len 8192   # token audit + Together files
```

`data/v1/manifest.json` has counts by source, family, kind, and label tier.
`instruction/lengths.json` tells you the p95 and max sequence length; raise or lower
`max_seq_length` in the config from that, not from guesswork.

## 3. Freeze the test set before training

```bash
python scripts/sample_test_frame.py data/v1 --per-family 350 --output data/v1/test
# hand data/v1/test/annotation.csv to two annotators with docs/annotation-guide.md
python scripts/import_labels.py data/v1/test --annotations ann1.csv ann2.csv adjud.csv --output data/v1/records/test.jsonl
```

Until the human labels are back, `records/test_frame.jsonl` (source labels) is a stand-in
that must not be reported as the final number.

## 4. Train (GPUs)

Local, one or more GPUs:

```bash
python train/train_lora.py --config configs/sft-qwen3.5-4b.json --data data/v1 --output runs/qdm-4b-v0 --merge
accelerate launch --num_processes 4 train/train_lora.py --config configs/sft-qwen3.5-4b.json --data data/v1 --output runs/qdm-4b-v0 --merge
```

Memory: Qwen3.5-4B in bf16 with LoRA r16, gradient checkpointing, batch 8 at 8k tokens fits
on one 80 GB GPU; drop `batch_size` to 4 and raise `gradient_accumulation_steps` to 2 on
smaller cards. `runs/<name>/run.json` records the resolved settings, row counts, and eval loss.

Together API instead of your own GPUs:

```bash
python train/train_together.py --config configs/sft-qwen3.5-4b.json --data data/v1 --launch
```

## 5. Evaluate, calibrate, report

```bash
python -m qdm.evaluate --provider local --model runs/qdm-4b-v0/merged --records data/v1/records/dev.jsonl --output outputs/v0/dev
python -m qdm.calibrate outputs/v0/dev/results.jsonl --output outputs/v0/temperatures.json
python -m qdm.evaluate --provider local --model runs/qdm-4b-v0/merged --records data/v1/records/test.jsonl --output outputs/v0/test
python -m qdm.report outputs/v0/test/results.jsonl --calibrate outputs/v0/dev/results.jsonl
```

Gates from doc 3: valid rate 100%, per-family accuracy within 5 points of annotator
agreement, permutation consistency above 95%, ECE below 0.05 per kind after calibration.

## 6. Serve and compare

```bash
serve/vllm.sh runs/qdm-4b-v0/merged qdm-4b-v0
python -m qdm.client examples/faithfulness-noul.json --base-url http://localhost:8000/v1 --model qdm-4b-v0 --temperatures outputs/v0/temperatures.json
python -m qdm.evaluate --provider endpoint --base-url http://localhost:8000/v1 --model qdm-4b-v0 --records data/v1/records/test.jsonl --output outputs/v0/test-served
```

The served and local numbers must agree; a gap means the regex constraint, the thinking
flag, or `top_logprobs` differs between the server and the contract. For the paired Jev
comparison, run tev1's `evaluation/public-third-party/run.py` protocol with this model as
the Qwen side (doc 4).

## What each artifact is for

| Artifact | Consumed by |
|---|---|
| `sources.lock.json` | fetch, manifest provenance |
| `data/<v>/records/*.jsonl` | evaluation, test sampling, audits |
| `data/<v>/sft/*.jsonl` | local trainer, Together launcher |
| `data/<v>/instruction/*.jsonl` | token audit; optional pre-rendered upload |
| `runs/<name>/{adapter,merged,run.json}` | evaluation, serving |
| `outputs/<v>/temperatures.json` | client and serving layer |
| `outputs/<v>/*/report.json` | the write-up |

## On a Kubernetes GPU cluster (Together Cloud or any cluster with the NVIDIA device plugin)

`k8s/` runs the same stages as Jobs on one shared PVC. The code is shipped as a ConfigMap
tarball of the checkout, so there is no image to build and no registry to push to; each job
installs the package into a stock `pytorch` or `python` image at start.

```bash
export KUBECONFIG=~/path/to/kubeconfig.yaml      # never commit this file
export HF_TOKEN=...                               # optional, only for gated sources
k8s/run.sh setup        # namespace qdm, 300Gi PVC, code ConfigMap; prints GPU nodes
k8s/run.sh data         # CPU job: lock, fetch, build --strict, render, sample test frame
k8s/run.sh logs qdm-data
k8s/run.sh train qdm-4b-v0 1      # GPU job; second arg = GPUs on one node (accelerate DDP)
k8s/run.sh logs qdm-train
k8s/run.sh eval qdm-4b-v0        # GPU job: dev eval, temperatures, test_frame eval, report
k8s/run.sh pull qdm-4b-v0        # copies outputs/, run.json, and the pinned sources.lock.json here
k8s/run.sh serve && k8s/run.sh port-forward   # vLLM on localhost:8000
python -m qdm.client examples/faithfulness-noul.json --base-url http://localhost:8000/v1 --model qdm-4b-v0 --temperatures outputs/qdm-4b-v0/temperatures.json
```

After `pull`, commit `sources.lock.json` (now pinned to commit shas) and `outputs/<run>/report.json`
alongside `runs/<run>/run.json`: that is the run record. Re-run `setup` after any code change
so the ConfigMap carries the new tarball. Job names are fixed; re-running a stage deletes the
previous Job of that name first, and its outputs on the PVC are replaced.

Memory per stage: the 4B at 8k tokens, LoRA r16, batch 8 fits an 80 GB card. For a B200 or
H200 you can raise `batch_size` to 16 in the config. The PVC holds the HF cache (~8 GB for
the 4B base), the dataset, checkpoints (4 × adapter), the merged model (~8 GB), and outputs.
