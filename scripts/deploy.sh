#!/usr/bin/env bash
# Deploy the whole platform to the cluster, in dependency order.
# Usage: ./scripts/deploy.sh   (after ./scripts/setup-cluster.sh)
set -euo pipefail
cd "$(dirname "$0")/.."

NS=ai-eye-screening
if command -v kubectl > /dev/null; then K=(kubectl); else K=(minikube kubectl --); fi
kc() { "${K[@]}" "$@"; }
step() { printf '\n==> %s\n' "$1"; }

# Create or update a ConfigMap from repo files (idempotent)
configmap() {
  local name="$1"; shift
  kc -n "$NS" create configmap "$name" "$@" --dry-run=client -o yaml | kc apply -f -
}

step "Namespace and shared configuration"
kc apply -f k8s/namespace.yaml -f k8s/config.yaml

step "ConfigMaps from repository files"
configmap postgres-init --from-file=init.sql=db/init.sql
configmap grafana-datasources --from-file=postgres.yml=grafana/provisioning/datasources/postgres.yml
configmap grafana-dashboard-providers --from-file=dashboards.yml=grafana/provisioning/dashboards/dashboards.yml
configmap grafana-dashboards --from-file=screening-overview.json=grafana/dashboards/screening-overview.json

step "Infrastructure: Kafka, MinIO, Postgres, MLflow"
kc apply -f k8s/kafka/kafka-cluster.yaml
kc apply -f k8s/minio/ -f k8s/postgres/ -f k8s/mlflow/
kc -n "$NS" rollout status statefulset/kafka --timeout=300s
for app in minio postgres mlflow; do
  kc -n "$NS" rollout status "deployment/$app" --timeout=300s
done

step "Kafka topics"
kc -n "$NS" delete job kafka-topics --ignore-not-found
kc apply -f k8s/kafka/topics.yaml
kc -n "$NS" wait --for=condition=complete job/kafka-topics --timeout=300s

step "Applications: inference API (+ autoscaler), stream processor, Grafana, nightly batch"
kc apply -f k8s/inference-api/ -f k8s/stream-processor/ -f k8s/grafana/ -f k8s/batch-training/
for app in inference-api stream-processor grafana; do
  kc -n "$NS" rollout status "deployment/$app" --timeout=300s
done

step "Demo: camera simulator (20 images)"
kc -n "$NS" delete job camera-simulator --ignore-not-found
kc apply -f k8s/camera-simulator/job.yaml

step "Deployed"
kc -n "$NS" get pods
cat <<'EOF'

Open the dashboard (keep this command running):
  kubectl -n ai-eye-screening port-forward svc/grafana 3000:3000
  -> http://localhost:3000/d/screening-overview?kiosk

Autoscaling demo:  ./scripts/load-test.sh
Remove everything: ./scripts/teardown.sh
EOF
