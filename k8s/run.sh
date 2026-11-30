#!/usr/bin/env bash
# Drive the pipeline on a Kubernetes cluster with GPUs. Needs kubectl pointed at the cluster
# (export KUBECONFIG=...). Every stage is a Job on the shared PVC; the code is shipped as a
# ConfigMap tarball of this checkout, so no registry or image build is needed.
#
#   k8s/run.sh setup                 # namespace, PVC, code ConfigMap (re-run after code changes)
#   PV=<retained pv> k8s/run.sh setup    # bind the workspace to an existing retained volume (survives the cluster)
#   R2_ENDPOINT=.. R2_BUCKET=.. AWS_ACCESS_KEY_ID=.. AWS_SECRET_ACCESS_KEY=.. k8s/run.sh setup   # qdm-r2 secret: final weights go to R2
#   k8s/run.sh tsa-check             # is Together Storage Accelerator's Hugging Face backend serving? (prefetch pulls through it when so)
#   k8s/run.sh events                # record node preemption and pod events to the volume (keeps them past the 1 h event TTL)
#   k8s/run.sh prefetch [MODEL]      # base model into the shared HF cache, through TSA when available (CPU)
#   k8s/run.sh data                  # lock + fetch + build + render + test frame     (CPU)
#   k8s/run.sh train [RUN] [GPUS]    # LoRA SFT; resumes from checkpoints after preemption (GPU)
#   FRESH=1 BATCH=2 ACCUM=1 k8s/run.sh train RUN 8   # discard an existing run dir; 8-GPU DDP, per-device batch 2
#                                    # effective batch = GPUS x BATCH x ACCUM
#   k8s/run.sh eval  [RUN]           # evaluate, calibrate, report                    (GPU)
#   k8s/run.sh serve                 # vLLM deployment + service                      (GPU)
#   k8s/run.sh compare [RUN]         # paired Jev comparison through the served model  (CPU)
#   k8s/run.sh export RUN [owner/name]  # copy weights to R2 (qdm-r2 secret) and/or a Hugging Face repo (private unless PRIVATE=0)
#   k8s/run.sh logs <job>            # follow a job's logs
#   k8s/run.sh pull [RUN]            # copy outputs/, run.json, and the pinned lock back here
#   k8s/run.sh port-forward          # localhost:8000 -> qdm-serve
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NS=qdm
K="kubectl -n $NS"

ship_code() {
  local tar; tar="$(mktemp -t qdm-src-XXXXXX.tar.gz)"
  # code only: committed results under outputs/ and runs/ would push the ConfigMap past its 1 MiB limit
  ( cd "$ROOT" && git ls-files -z -- . ':!outputs' ':!runs' | tar --null -T - -czf "$tar" )
  kubectl create configmap qdm-src -n "$NS" --from-file=src.tar.gz="$tar" --dry-run=client -o yaml | kubectl apply -f -
  rm -f "$tar"
  echo "code shipped: $(cd "$ROOT" && git rev-parse --short HEAD)"
}

# Together Storage Accelerator (TSA): a caching proxy on every GPU node, reached through the `tsa`
# Service. Its Hugging Face backend (enabled with -hf-endpoint on the proxy) serves the Hub's API and
# file bytes at the service root, cached on the cluster's NVMe. Its responses carry no ETag, which the
# stock huggingface_hub and datasets clients require, so the prefetch stage pulls the base model with
# scripts/tsa_pull.py (which verifies sha256 instead) and the data stage keeps using the Hub directly.
# R2 objects are read through TSA at $TSA/r2/<bucket>/<key>; the export step verifies uploads that way.
TSA="${TSA:-http://tsa.tsa.svc.cluster.local:18080}"

tsa_check() {  # prints the accelerator's HF endpoint when it is healthy, else nothing; diagnostics on stderr
  if ! kubectl -n tsa get svc tsa >/dev/null 2>&1; then
    echo "TSA: no tsa/tsa Service on this cluster; using huggingface.co" >&2; return
  fi
  local out
  out="$($K run "tsa-check-$RANDOM" --rm -i --restart=Never --image=python:3.12-slim --quiet --command -- python3 -c "
import urllib.request, time, json
url = '$TSA/api/models/Qwen/Qwen3.5-4B'
t0 = time.monotonic()
try:
    with urllib.request.urlopen(url, timeout=30) as r:
        sha = json.load(r)['sha']; print(f'OK {r.status} commit {sha[:12]} in {time.monotonic()-t0:.2f}s from {url}')
except Exception as e:
    body = getattr(e, 'read', lambda: b'')()[:200].decode(errors='replace').replace(chr(10), ' ')
    print(f'FAIL {type(e).__name__}: {e} {body}')
" 2>/dev/null | grep -E '^(OK|FAIL)' || echo "FAIL probe pod did not run")"
  echo "TSA: $out" >&2
  if [[ "$out" == OK* ]]; then echo "$TSA"; else echo "TSA: Hugging Face backend not serving (is -hf-endpoint set on the proxy?); using huggingface.co" >&2; fi
}

run_job() {  # name file [ENV=VAL ...]
  local name="$1" file="$2"; shift 2
  $K delete job "$name" --ignore-not-found --wait=true
  local yaml; yaml="$(cat "$ROOT/k8s/$file")"
  for kv in "$@"; do
    local key="${kv%%=*}" val="${kv#*=}"
    yaml="$(printf '%s' "$yaml" | sed -E "s|(\{name: $key, value: )\"?[^}\"]*\"?\}|\1\"$val\"}|")"
    if [[ "$key" == "GPUS" ]]; then  # the pod must request as many GPUs as accelerate will launch on
      yaml="$(printf '%s' "$yaml" | sed -E "s|nvidia.com/gpu: [0-9]+|nvidia.com/gpu: $val|g")"
    fi
  done
  printf '%s' "$yaml" | kubectl apply -f -
  echo "started job/$name; follow with: k8s/run.sh logs $name"
}

case "${1:-}" in
  setup)
    if [[ -n "${PV:-}" ]]; then   # bind the workspace to an existing retained volume instead of provisioning one
      kubectl create namespace "$NS" --dry-run=client -o yaml | kubectl apply -f -
      SC="$(kubectl get pv "$PV" -o jsonpath='{.spec.storageClassName}')"; SIZE="$(kubectl get pv "$PV" -o jsonpath='{.spec.capacity.storage}')"
      printf 'apiVersion: v1\nkind: PersistentVolumeClaim\nmetadata: {name: qdm-work, namespace: %s}\nspec:\n  accessModes: [ReadWriteMany]\n  storageClassName: %s\n  volumeName: %s\n  resources: {requests: {storage: %s}}\n' "$NS" "$SC" "$PV" "$SIZE" | kubectl apply -f -
    else
      kubectl apply -f "$ROOT/k8s/00-namespace-storage.yaml"
    fi
    if [[ -n "${HF_TOKEN:-}" ]]; then
      $K create secret generic qdm-secrets --from-literal=HF_TOKEN="$HF_TOKEN" --dry-run=client -o yaml | kubectl apply -f -
    fi
    if [[ -n "${R2_BUCKET:-}" ]]; then   # where final weights are copied; see scripts/export_run.py
      : "${R2_ENDPOINT:?set R2_ENDPOINT}" "${AWS_ACCESS_KEY_ID:?set AWS_ACCESS_KEY_ID}" "${AWS_SECRET_ACCESS_KEY:?set AWS_SECRET_ACCESS_KEY}"
      $K create secret generic qdm-r2 --from-literal=R2_ENDPOINT="$R2_ENDPOINT" --from-literal=R2_BUCKET="$R2_BUCKET" \
        --from-literal=R2_PREFIX="${R2_PREFIX:-qdm}" --from-literal=AWS_ACCESS_KEY_ID="$AWS_ACCESS_KEY_ID" \
        --from-literal=AWS_SECRET_ACCESS_KEY="$AWS_SECRET_ACCESS_KEY" --dry-run=client -o yaml | kubectl apply -f -
    fi
    ship_code
    $K get nodes -o custom-columns=NAME:.metadata.name,GPU:.status.allocatable.nvidia\\.com/gpu,TYPE:.metadata.labels.nvidia\\.com/gpu\\.product 2>/dev/null || true
    ;;
  prefetch) run_job qdm-prefetch 05-job-prefetch.yaml "MODEL=${2:-Qwen/Qwen3.5-4B}" "TSA_HF=$(tsa_check)" ;;
  data)  run_job qdm-data 10-job-data.yaml ;;
  tsa-check) tsa_check >/dev/null ;;
  events) kubectl apply -f "$ROOT/k8s/15-events-recorder.yaml"; $K rollout restart deployment/qdm-events >/dev/null; $K rollout status deployment/qdm-events --timeout=300s ;;
  train) run_job qdm-train 20-job-train.yaml "RUN=${2:-qdm-4b-v0}" "GPUS=${3:-1}" "FRESH=${FRESH:-0}" "LAUNCH_ID=$(date +%s)" "BATCH=${BATCH:-2}" "ACCUM=${ACCUM:-4}" ;;
  eval)  run_job qdm-eval 30-job-eval.yaml "RUN=${2:-qdm-4b-v0}" ;;
  serve) kubectl apply -f "$ROOT/k8s/40-serve.yaml"; $K rollout status deployment/qdm-serve ;;
  compare) run_job qdm-compare 35-job-compare.yaml "RUN=${2:-qdm-4b-v0}" ;;
  export) run_job qdm-export 50-job-export.yaml "RUN=${2:-qdm-4b-v0}" "HF_REPO=${3:-}" "PRIVATE=${PRIVATE:-1}" ;;
  logs)  $K wait --for=condition=Ready "pod/$($K get pod -l job-name="$2" -o jsonpath='{.items[0].metadata.name}')" --timeout=600s || true
         $K logs -f "job/$2" ;;
  pull)
    RUN="${2:-qdm-4b-v0}"
    POD="qdm-pull-$RANDOM"
    $K run "$POD" --image=python:3.12-slim --restart=Never --overrides='{"spec":{"volumes":[{"name":"w","persistentVolumeClaim":{"claimName":"qdm-work"}}],"containers":[{"name":"p","image":"python:3.12-slim","command":["sleep","3600"],"volumeMounts":[{"name":"w","mountPath":"/work","subPath":"qdm"}]}]}}'
    $K wait --for=condition=Ready "pod/$POD" --timeout=300s
    mkdir -p "$ROOT/outputs" "$ROOT/runs/$RUN"
    $K cp "$POD:/work/outputs/$RUN" "$ROOT/outputs/$RUN"
    $K cp "$POD:/work/runs/$RUN/run.json" "$ROOT/runs/$RUN/run.json"
    for f in events.jsonl export.json; do $K cp "$POD:/work/runs/$RUN/$f" "$ROOT/runs/$RUN/$f" 2>/dev/null || true; done
    $K cp "$POD:/work/cluster-events.jsonl" "$ROOT/runs/$RUN/cluster-events.jsonl" 2>/dev/null || true
    $K cp "$POD:/work/sources.lock.json" "$ROOT/sources.lock.json" && echo "pinned sources.lock.json updated; commit it"
    $K delete pod "$POD" --wait=false
    ;;
  port-forward) $K port-forward svc/qdm-serve 8000:8000 ;;
  *) sed -n '2,25p' "$0"; exit 2 ;;
esac
