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
comparison, `k8s/run.sh serve && k8s/run.sh compare <run>` runs tev1's
`evaluation/public-third-party` protocol (`scripts/paired_jev.py`) through the served model;
`k8s/run.sh pull` brings `outputs/<run>/paired-jev/` back. vLLM spells the regex constraint
as `structured_outputs`, so the client and evaluator take `--dialect vllm` there (prompt bytes
and sampling are identical).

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

**Export before anything else.** Weights live only on the cluster volume until
`HF_TOKEN=... k8s/run.sh setup && k8s/run.sh export <run> <owner/name>` copies the adapter and
merged model to a Hugging Face repo (private by default). The first run's cluster was torn down
before its weights were exported; do this as soon as training finishes.

After `pull`, commit `sources.lock.json` (now pinned to commit shas) and `outputs/<run>/report.json`
alongside `runs/<run>/run.json`: that is the run record. Re-run `setup` after any code change
so the ConfigMap carries the new tarball. Job names are fixed; re-running a stage deletes the
previous Job of that name first, and its outputs on the PVC are replaced.

What the first real run on Together Cloud taught (2 nodes × 8 H100 80 GB, VAST storage):

- **Memory.** Per-device batch 8 ran out of memory on the first step: the fp32 logits over the
  full sequence for 8 × ~3.4k tokens × 150k vocab are ~17 GB on their own. The job now runs
  per-device batch 2 (`BATCH`) and reaches the recipe's batch through `ACCUM` and GPUs
  (effective batch = GPUS × BATCH × ACCUM). `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  is set. A cleaner fix is a custom loss that keeps only the last few positions' logits.
- **Throughput.** One H100 at batch 2 × accum 4: ~1.9 s/step, 34k steps, ~18 h. Eight GPUs
  with DDP at batch 2 × accum 1 (effective 16): ~1.4 steps/s, 17k steps, ~3.3 h. Run with
  `FRESH=1 BATCH=2 ACCUM=1 k8s/run.sh train qdm-4b-v0 8`.
- **Kernels.** Qwen3.5 has gated-delta linear-attention layers. `flash-linear-attention`
  installs from PyPI and is used automatically. `causal-conv1d` needs a wheel matching the
  image's torch/CUDA pair and fell back to the reference kernel; the job tolerates that.
- **Hub rate limits.** 8 ranks × 16 tokenizer workers all asked huggingface.co for the chat
  template and were rate-limited. GPU jobs now run with `HF_HUB_OFFLINE=1` against the
  prefetched cache, and tokenizer workers are divided by `WORLD_SIZE`.
- **Image drift.** The `pytorch` image ships Python 3.11, an old `jinja2`, and a torchvision
  that breaks once pip upgrades torch. The jobs uninstall torchvision/torchaudio, the package
  allows Python 3.11, and `jinja2>=3.1.6` is pinned. transformers 5 removed `warmup_ratio`
  and `group_by_length`; the trainer passes warmup as steps and drops unknown arguments
  with a printed warning.
- **Tokenization.** 136k rows took ~20 min on one core; the trainer now encodes in a process
  pool (~30 s on 16 cores).
- **DDP hangs.** Two 8-GPU runs stalled in `backward()` with 0% GPU, at steps 6517 and 6699
  (~1h45m in); the second began minutes after the cluster's other preemptible node was
  reclaimed and every cluster service was rescheduled onto the training node. No NCCL
  timeout fired. The trainer's watchdog (`STALL_SECONDS`, 10 min, fed by step, eval-batch,
  log and save events) dumps all stacks and exits 3, the Job retries, and `--resume` picks
  up the last checkpoint (every 500 steps). `kill -USR1 <pid>` dumps stacks on demand.
- **Preemption is routine.** The test cluster reclaimed the training node four times in one
  3.5 h run (roughly hourly). Each retry resumed from the last 500-step checkpoint and lost
  about 15 min (pod setup plus the unsaved steps); `backoffLimit` is 20 for that reason.
- **FRESH is per launch, not per pod.** The first retry after a watchdog exit wiped the run
  dir, checkpoints included, because `FRESH=1` was a plain pod env var. `k8s/run.sh` now
  stamps a `LAUNCH_ID` and the pod wipes only when `/work/runs/$RUN/.launch_id` differs.

The run that produced `outputs/qdm-4b-v0/report.json`: four node preemptions and one
watchdog exit across ~6 h of wall clock for about 4.7 h of 8-GPU training (`train_runtime` in
`run.json` covers only the last resumed segment). Eval on one GPU took 11 min.

**Together Storage Accelerator.** Clusters that run TSA expose a caching proxy as the `tsa`
Service. It fronts object storage (`<service>/r2/<bucket>/<key>` for an R2 source) and, when its
Hugging Face backend is enabled, the Hub's API and file bytes at the service root, all cached on
the cluster's NVMe: one origin fetch per cluster, served even when the origin is throttled.
`k8s/run.sh tsa-check` reports whether the Hugging Face backend answers. When it does, `prefetch`
pulls the base model through it with `scripts/tsa_pull.py`; otherwise it uses huggingface.co.
The accelerator's file responses carry no ETag, which the stock `huggingface_hub` and `datasets`
clients require, so `HF_ENDPOINT=<accelerator>` does not work with them: `tsa_pull.py` verifies
sha256 instead, and the data stage keeps using the Hub. Training, eval and serving read the
volume's HF cache offline and are unaffected. `runs/jasmine-1-4b/tsa-bench.json` has the measured
pull times. The export step reads uploaded weights back through the R2 route to verify them.

The PVC holds the HF cache (~11 GB for the 4B base), the raw source cache, the dataset,
checkpoints (4 × adapter), the merged model (~8 GB), and outputs.
