#!/usr/bin/env bash
# Drive the pipeline on a Kubernetes cluster with GPUs. Needs kubectl pointed at the cluster
# (export KUBECONFIG=...). Every stage is a Job on the shared PVC; the code is shipped as a
# ConfigMap tarball of this checkout, so no registry or image build is needed.
#
#   k8s/run.sh setup                 # namespace, PVC, code ConfigMap (re-run after code changes)
#   k8s/run.sh prefetch [MODEL]      # download the base model into the shared HF cache (CPU)
#   k8s/run.sh data                  # lock + fetch + build + render + test frame     (CPU)
#   k8s/run.sh train [RUN] [GPUS]    # LoRA SFT; resumes from checkpoints after preemption (GPU)
#   FRESH=1 BATCH=2 ACCUM=1 k8s/run.sh train RUN 8   # discard an existing run dir; 8-GPU DDP, per-device batch 2
#                                    # effective batch = GPUS x BATCH x ACCUM
#   k8s/run.sh eval  [RUN]           # evaluate, calibrate, report                    (GPU)
#   k8s/run.sh serve                 # vLLM deployment + service                      (GPU)
#   k8s/run.sh compare [RUN]         # paired Jev comparison through the served model  (CPU)
#   k8s/run.sh logs <job>            # follow a job's logs
#   k8s/run.sh pull [RUN]            # copy outputs/, run.json, and the pinned lock back here
#   k8s/run.sh port-forward          # localhost:8000 -> qdm-serve
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NS=qdm
K="kubectl -n $NS"

ship_code() {
  local tar; tar="$(mktemp -t qdm-src-XXXXXX.tar.gz)"
  ( cd "$ROOT" && git ls-files -z | tar --null -T - -czf "$tar" )
  kubectl create configmap qdm-src -n "$NS" --from-file=src.tar.gz="$tar" --dry-run=client -o yaml | kubectl apply -f -
  rm -f "$tar"
  echo "code shipped: $(cd "$ROOT" && git rev-parse --short HEAD)"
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
    kubectl apply -f "$ROOT/k8s/00-namespace-storage.yaml"
    if [[ -n "${HF_TOKEN:-}" ]]; then
      $K create secret generic qdm-secrets --from-literal=HF_TOKEN="$HF_TOKEN" --dry-run=client -o yaml | kubectl apply -f -
    fi
    ship_code
    $K get nodes -o custom-columns=NAME:.metadata.name,GPU:.status.allocatable.nvidia\\.com/gpu,TYPE:.metadata.labels.nvidia\\.com/gpu\\.product 2>/dev/null || true
    ;;
  prefetch) run_job qdm-prefetch 05-job-prefetch.yaml "MODEL=${2:-Qwen/Qwen3.5-4B}" ;;
  data)  run_job qdm-data 10-job-data.yaml ;;
  train) run_job qdm-train 20-job-train.yaml "RUN=${2:-qdm-4b-v0}" "GPUS=${3:-1}" "FRESH=${FRESH:-0}" "LAUNCH_ID=$(date +%s)" "BATCH=${BATCH:-2}" "ACCUM=${ACCUM:-4}" ;;
  eval)  run_job qdm-eval 30-job-eval.yaml "RUN=${2:-qdm-4b-v0}" ;;
  serve) kubectl apply -f "$ROOT/k8s/40-serve.yaml"; $K rollout status deployment/qdm-serve ;;
  compare) run_job qdm-compare 35-job-compare.yaml "RUN=${2:-qdm-4b-v0}" ;;
  logs)  $K wait --for=condition=Ready "pod/$($K get pod -l job-name="$2" -o jsonpath='{.items[0].metadata.name}')" --timeout=600s || true
         $K logs -f "job/$2" ;;
  pull)
    RUN="${2:-qdm-4b-v0}"
    POD="qdm-pull-$RANDOM"
    $K run "$POD" --image=python:3.12-slim --restart=Never --overrides='{"spec":{"volumes":[{"name":"w","persistentVolumeClaim":{"claimName":"qdm-work"}}],"containers":[{"name":"p","image":"python:3.12-slim","command":["sleep","3600"],"volumeMounts":[{"name":"w","mountPath":"/work"}]}]}}'
    $K wait --for=condition=Ready "pod/$POD" --timeout=300s
    mkdir -p "$ROOT/outputs" "$ROOT/runs/$RUN"
    $K cp "$POD:/work/outputs/$RUN" "$ROOT/outputs/$RUN"
    $K cp "$POD:/work/runs/$RUN/run.json" "$ROOT/runs/$RUN/run.json"
    $K cp "$POD:/work/sources.lock.json" "$ROOT/sources.lock.json" && echo "pinned sources.lock.json updated; commit it"
    $K delete pod "$POD" --wait=false
    ;;
  port-forward) $K port-forward svc/qdm-serve 8000:8000 ;;
  *) sed -n '2,17p' "$0"; exit 2 ;;
esac
