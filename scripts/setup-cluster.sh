#!/usr/bin/env bash
# Create the local Kubernetes cluster (minikube) and load what it needs:
# app images, trained model weights and demo images.
# Usage: ./scripts/setup-cluster.sh   (from repo root, Docker Desktop running)
set -euo pipefail
cd "$(dirname "$0")/.."

CPUS="${MINIKUBE_CPUS:-4}"
MEMORY="${MINIKUBE_MEMORY:-6144}"
IMAGES=(inference-api camera-simulator stream-processor mlflow-server daily-stats)

step() { printf '\n==> %s\n' "$1"; }
fail() { printf 'ERROR: %s\n' "$1" >&2; exit 1; }

command -v minikube > /dev/null || fail "minikube not found (brew install minikube)"
command -v docker > /dev/null || fail "docker not found"
[ -f models/model.pt ] || fail "models/model.pt missing: train the model first (step 6)"
ls data/sample/*.jpg > /dev/null 2>&1 || fail "no demo images in data/sample"

step "Starting minikube (${CPUS} CPUs, ${MEMORY} MB)"
if minikube status > /dev/null 2>&1; then
  echo "Already running"
else
  minikube start --driver=docker --cpus="$CPUS" --memory="$MEMORY"
fi

step "Enabling metrics-server (needed by the autoscaler)"
minikube addons enable metrics-server

step "Building images with docker compose"
docker compose --profile batch build inference-api camera-simulator stream-processor mlflow daily-stats

step "Loading images into the cluster (inference-api is large, be patient)"
for image in "${IMAGES[@]}"; do
  echo "  - ${image}:latest"
  minikube image load "${image}:latest"
done

step "Copying model weights and demo images to the cluster node"
minikube ssh "sudo mkdir -p /data/models /data/sample && sudo chmod 777 /data/models /data/sample"
minikube cp models/model.pt /data/models/model.pt
for file in data/sample/*.jpg; do
  minikube cp "$file" "/data/sample/$(basename "$file")"
done

step "Cluster ready. Next: ./scripts/deploy.sh"
