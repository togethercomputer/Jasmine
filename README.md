<p align="center">
  <a href="https://www.together.ai/gpu-clusters">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/together-logo-dark.svg">
      <img src="docs/assets/together-logo-light.svg" alt="together.ai" width="238">
    </picture>
  </a>
</p>

<h1 align="center">Jasmine: fine-tuning on preemptible GPUs</h1>

<p align="center">
  A complete, measured example of training on preemptible <a href="https://www.together.ai/gpu-clusters">Together GPU Clusters</a>:<br>
  the node under the job was reclaimed four times in one evening, and the run finished on its own.<br>
  Half the price of on-demand, without losing the run.
</p>

<p align="center">
  <a href="https://www.together.ai/gpu-clusters"><img alt="Together GPU Clusters" src="https://img.shields.io/badge/Together-GPU%20Clusters-FC4C02?style=flat-square&labelColor=010120"></a>
  <a href="https://docs.together.ai/docs/preemptible-compute"><img alt="Preemptible compute" src="https://img.shields.io/badge/compute-preemptible-EF2CC1?style=flat-square&labelColor=010120"></a>
  <a href="https://www.together.ai/blog/introducing-together-storage-accelerator"><img alt="Together Storage Accelerator" src="https://img.shields.io/badge/storage-accelerator-CAAEF5?style=flat-square&labelColor=010120"></a>
  <img alt="8x H100" src="https://img.shields.io/badge/GPUs-8%C3%97%20H100-197ECF?style=flat-square&labelColor=010120">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-999999?style=flat-square&labelColor=010120"></a>
</p>

---

Preemptible GPUs are the same hardware as on-demand at half the price, on one condition: a node
can be reclaimed with five minutes of notice. This repository is everything it took to make that a
good deal for a real fine-tune: the trainer, the Kubernetes manifests, the storage layout, the
timeline tooling, and the mistakes. The workload is **Jasmine 1-4B**, a small decision model
(details [below](#the-workload-jasmine-1-4b)); the lessons apply to any job that can checkpoint.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/first-run-timeline-dark.svg">
    <img src="docs/assets/first-run-timeline-light.svg" alt="Timeline of the first run: five training segments separated by four node reclaims between 18:20 and 00:29 UTC" width="880">
  </picture>
</p>

| | First run, 8× preemptible H100 |
|---|---|
| Work | 17,050 optimizer steps, about 4.7 hours of training |
| Interruptions | 4 node reclaims |
| Wall clock | 6 h 9 min, 77% of it training |
| Human intervention after launch | none |
| Cost at $2.00 per preemptible GPU-hour | about $98 |
| Same training on demand at $3.99 | about $150 |

Prices are Together's list prices in November 2026; check the [pricing page](https://www.together.ai/pricing).

## The six rules

A preemptible job is a sequence of short jobs that share a checkpoint directory. Everything here
follows from treating the checkpoint, not the pod, as the unit of progress.

| Rule | What it means here | Where |
|---|---|---|
| **1. Checkpoint to shared storage, often** | Adapter, optimizer and scheduler every 250 steps (under four minutes of work) to a shared volume; keep the last four | `train/train_lora.py` |
| **2. Resume by default** | A Kubernetes Job replaces a killed pod; the trainer always starts from the newest *complete* checkpoint, skipping any that a kill interrupted mid-save | `k8s/20-job-train.yaml`, `latest_complete_checkpoint` |
| **3. A retry must never erase what it resumes from** | "Start fresh" is stamped per launch, not per pod, so an automatic retry cannot wipe the run directory | `LAUNCH_ID` in `k8s/run.sh` |
| **4. Detect stalls yourself** | A heartbeat watchdog dumps every thread's stack and exits after ten idle minutes, turning a silent stall into an ordinary retry | `install_watchdog` |
| **5. Make a cold pod cheap** | The Python environment, base model and dataset live on the volume; a replacement pod activates them instead of installing for minutes | `k8s/env.sh` |
| **6. Get final weights off the cluster** | The last step of the training job copies weights to object storage with a SHA-256 manifest and reads them back to verify | `scripts/export_run.py` |

Each rule exists because its absence cost us something. Rule 3 cost a restart from step zero.
Rule 6 cost the first model outright: the cluster was torn down with the only copy on it.

## What a reclaim looks like

On Together GPU Clusters, when a preemptible node is needed back:

1. The node is cordoned and a `TogetherPreemptionNotified` event appears on it.
2. Pods get `SIGTERM` and up to five minutes to save state and exit.
3. The node is removed. The cluster keeps its preemptible target and refills as capacity returns.

And what this job does about it:

4. The Job controller creates a replacement pod; with a second preemptible node in the cluster it
   schedules immediately instead of waiting for capacity.
5. The pod unpacks the code, activates the environment from the volume, tokenizes, and finds the
   newest complete checkpoint.
6. Training resumes with optimizer and scheduler state intact. The loss curve has no seam.

Watch for reclaims with one command:

```bash
kubectl get events -A --field-selector reason=TogetherPreemptionNotified --watch
```

`k8s/run.sh events` runs a small recorder that saves those events to the volume, because Kubernetes
forgets them after an hour and a run lasts longer. The trainer writes its own timeline next to it
(pod start, environment ready, resume point, first step, every checkpoint, memory, end), so the
cost of each interruption is measured rather than remembered.

| Restart cost per interruption | First run | Retrain |
|---|---|---|
| Environment | 5–8 min of `pip install` in every pod | built once (4 min 12 s), then 13–22 s to activate |
| Pod start to first training step | 10–13 min | 6–7 min |
| Work redone | up to 500 steps | 100 and 250 steps (2% of the run) |

### The retrain: no reclaims, same machinery

The retrain ran on a second cluster that never reclaimed the node. Every interruption was ours, and
the job absorbed each one the way it absorbs a reclaim. The sanitized timeline is
`runs/jasmine-1-4b/timeline.json`.

| Pod | Steps trained | Training time | What ended it |
|---|---:|---:|---|
| 1 | 0 → 6,600 | 98 min | stalled at the container memory limit |
| 2 | 6,500 → 11,750 | 77 min | killed for memory, in the middle of a checkpoint save |
| 3–5 | none | | failed on the half-written checkpoint |
| 6 | 11,500 → 17,050, dev eval, merge | 90 min | finished |

5 h 50 min from launch to merged weights, 74% of it productive steps. Three things it taught:

- **A memory limit is a preemption you schedule for yourself.** Host memory climbs to about 16 GB
  per rank over 5,000 steps and then flattens. Eight ranks at 16 GB is the 128Gi limit the manifest
  used to carry, so every pod that ran long enough stalled or was killed there. The limit is now
  600Gi on a node with about 900 GiB. Where the memory goes is still open.
- **A kill can land inside a save.** The newest checkpoint directory held no weights, and three
  retries failed on it before the resume logic learned to skip incomplete checkpoints (rule 2).
- **An in-process watchdog is only as fast as the process.** It fired after ten minutes; the
  starved pod took another 35 to exit. A liveness probe on the heartbeat is the stronger version.

## Storage: three tiers for three failures

| Tier | What lives there | What it protects against |
|---|---|---|
| Shared retained volume (RWX) | checkpoints, Python environment, base model cache, dataset, run timeline | a node being reclaimed: the next pod, on any node, mounts the same files |
| Object storage (Cloudflare R2 or any S3-compatible bucket) | final adapter and merged weights, run record, manifest | the cluster or the volume going away |
| [Together Storage Accelerator](https://www.together.ai/blog/introducing-together-storage-accelerator) | node-local NVMe cache in front of object storage and Hugging Face | slow or rate-limited origins, and repeated cold pulls by every new node |

Bind the workspace to a volume with a *retain* policy (`PV=<name> k8s/run.sh setup`). A
dynamically provisioned claim is deleted with the cluster, and so is everything on it.

Pulling the 9.3 GB base model on the cluster, sixteen parallel streams (`runs/jasmine-1-4b/tsa-bench.json`):

| Path | Time | Throughput |
|---|---:|---:|
| huggingface.co directly | 14.2 s | 0.66 GB/s |
| through Storage Accelerator, cold cache | 18.6 s | 0.50 GB/s |
| through Storage Accelerator, cached | 9.3 s | 1.0 GB/s |

The accelerator's Hugging Face responses carry no ETag, which the stock `huggingface_hub` client
requires, so `scripts/tsa_pull.py` pulls through it and verifies SHA-256 instead.

## Run it on a Together GPU Cluster

Create a cluster with preemptible nodes ([docs](https://docs.together.ai/docs/preemptible-compute)),
point `KUBECONFIG` at it, then:

```bash
PV=<retained-volume> k8s/run.sh setup    # namespace, workspace on a volume that outlives the cluster, ship the code
R2_ENDPOINT=... R2_BUCKET=... AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... k8s/run.sh setup   # where final weights go
k8s/run.sh events                        # record node preemption events to the volume
k8s/run.sh prefetch                      # base model into the shared cache, through Storage Accelerator when available
k8s/run.sh data                          # pin, fetch, build, validate, render
FRESH=1 BATCH=2 ACCUM=1 k8s/run.sh train jasmine-1-4b 8   # 8-GPU LoRA SFT; resumes itself, exports to R2 at the end
k8s/run.sh eval jasmine-1-4b             # dev eval, temperatures, test frame, report
k8s/run.sh pull jasmine-1-4b             # run record and reports back into this checkout
```

Every stage is a Job on the shared volume. The code ships as a ConfigMap tarball of this checkout,
so there is no image to build and no registry to run. `docs/06-runbook.md` has every command and
what each first real run taught.

No cluster handy? The whole pipeline also runs on a laptop with a toy model:

```bash
pip install -e ".[data,train]"
python -m unittest discover -s tests -t .              # offline tests
python scripts/smoke_e2e.py --workdir /tmp/qdm-smoke   # full pipeline on CPU, about a minute
```

## What we got wrong, so you can skip it

- **A retry that erased its own checkpoints.** A per-pod "fresh" flag made the first automatic retry
  wipe the run directory. Cost: two hours.
- **A finished model that never left the cluster.** The volume's reclaim policy was delete, and the
  cluster was torn down. Cost: the model. The code, data pins and results survived because they were in git.
- **"DDP hangs" that were a memory limit.** Three stalls near step 6,600 with every rank idle in
  `backward()` turned out to be host memory growing by tens of megabytes per step until it met a
  128 GiB container limit on a 900 GiB node. The watchdog kept the run alive before we understood it;
  the timeline is what explained it.
- **Resuming from a half-written checkpoint.** A kill landed mid-save, the newest directory had no
  weights, and every retry chose it. Completeness is now part of "newest".

Still open: checkpointing on the `SIGTERM` drain notice so a reclaim costs zero steps, caching the
tokenized dataset, and mirroring checkpoints (not just final weights) to object storage.

## The workload: Jasmine 1-4B

A Jev-style **quality decision model**: give it a `state` and a typed question (a choice, a score,
or a yes/no), get back one option letter with a calibrated probability, no prose. It is a rank-16
LoRA on Qwen3.5-4B trained on 136,392 decisions from seven public sources and three rule-labeled
synthetic families, with a prompt format byte-compatible with Together's open
[Tev1](https://www.together.ai/blog/how-to-train-your-own-jev). The plan and reasoning are in
`docs/01` through `05`.

### First run: `qdm-4b-v0`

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

### Retrain: `jasmine-1-4b`

Same recipe, data and seed on the second cluster. Full numbers: `outputs/jasmine-1-4b/report.json`.

| Family | n | Accuracy | ECE raw → calibrated | Brier |
|---|---:|---:|---:|---:|
| policy_routing (synthetic, possible-worlds) | 970 | 0.985 | 0.014 → 0.011 | 0.028 |
| criterion_check (MultiNLI, BoolQ, synthetic constraints) | 880 | 0.944 | 0.039 → 0.014 | 0.083 |
| tool_call (synthetic defects) | 437 | 1.000 | 0.000 → 0.001 | 0.000 |
| faithfulness (XSum) | 573 | 0.883 | 0.074 → 0.053 | 0.176 |
| pairwise_preference (hh-rlhf, UltraFeedback) | 1,188 | 0.706 | 0.139 → 0.031 | 0.384 |
| rubric_score (HelpSteer2, 0–4) | 312 | 0.375 exact, 0.846 within one | 0.298 → 0.080 | 0.692 |
| **all** | 4,360 | 0.845 | 0.077 → 0.021 | 0.200 |

The recipe reproduces: 0.845 against the first run's 0.843, calibrated ECE 0.021 against 0.022,
training loss 0.142 and dev loss 0.274. Per-family differences between the two runs are small
and have not been tested for significance. The paired comparison against Jev below was run on the
first model and has not been repeated on the retrain.

The retrained weights and their model page are on Hugging Face as `Jasmine-1-4B` (private while
this repository is): merged weights at the root, the LoRA adapter under `adapter/`, and the run
record, report, temperatures and timeline under `run/`. `k8s/run.sh export RUN owner/name` builds
the page from the run's own records.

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

The first run's weights were lost with its cluster (see above); `jasmine-1-4b` is the retrain,
and its record is in `runs/jasmine-1-4b/`.

## Layout

| Path | What |
|---|---|
| `k8s/run.sh` | one driver for every stage: setup, events, prefetch, data, train, eval, serve, compare, export, pull |
| `k8s/20-job-train.yaml`, `k8s/env.sh` | the preemption-tolerant training Job; the Python environment that lives on the volume |
| `k8s/15-events-recorder.yaml`, `scripts/record_events.py` | keeps node and pod events past Kubernetes' one-hour window |
| `train/train_lora.py` | LoRA SFT with completion-only loss, watchdog, complete-checkpoint resume, run timeline |
| `scripts/export_run.py` | final weights to R2 (and optionally Hugging Face) with a SHA-256 manifest and read-back |
| `scripts/tsa_pull.py` | verified model pull through Together Storage Accelerator |
| `scripts/render_timeline.py`, `docs/assets/` | the timeline figure above, light and dark |
| `qdm/` | decision contract, probabilities, calibration, data builders, evaluator, report, endpoint client |
| `scripts/` | lock and fetch sources, build and validate the dataset, test-frame sampling, paired Jev comparison, CPU smoke test |
| `configs/`, `sources.lock.json` | training settings, data mix, pinned public sources with licenses |
| `serve/`, `k8s/40-serve.yaml` | vLLM serving |
| `runs/`, `outputs/` | run records, reports and measurements from real runs |
| `docs/01-05`, `docs/06-runbook.md` | contract, data recipe, training and calibration, evaluation, cost; every command from clone to served model |
| `tests/` | contract, data, trainer, export, downloader, and a hygiene test that keeps credentials and cluster identifiers out of git |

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

## Sources

- Preemptible compute on Together GPU Clusters: [announcement](https://www.together.ai/blog/introducing-preemptible-compute-the-same-compute-half-the-price) · [docs](https://docs.together.ai/docs/preemptible-compute)
- Together Storage Accelerator: https://www.together.ai/blog/introducing-together-storage-accelerator
- Tev1 recipe, run record, paired Jev rerun: https://github.com/togethercomputer/tev1
- Tev1 weights: https://huggingface.co/togethercomputer/Tev1-4B-experimental
- Together's write-up: https://www.together.ai/blog/how-to-train-your-own-jev
- Jev overviews (third-party; TypeSafe has not published architecture, weights, or a paper):
  https://www.datacamp.com/blog/system-one-models-jev ·
  https://www.firecrawl.dev/blog/what-is-jev ·
  https://www.analyticsvidhya.com/blog/2026/10/jev-vs-llm-as-a-judge-evals/ ·
  https://amplitude.com/blog/jev-analysis

## License

MIT for code and original documentation. Third-party datasets and model weights referenced
here keep their own terms; see `sources.lock.json`. The Together AI name and logo are trademarks
of their owner and are not covered by the MIT license.

---

<p align="center">
  Built and measured on <a href="https://www.together.ai/gpu-clusters">Together GPU Clusters</a> ·
  <a href="https://docs.together.ai/docs/preemptible-compute">Preemptible compute docs</a> ·
  <a href="https://www.together.ai/pricing">Pricing</a>
</p>
