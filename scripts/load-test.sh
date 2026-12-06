#!/usr/bin/env bash
# Autoscaling demo: simulate a screening campaign peak, watch the API scale out.
# Usage: ./scripts/load-test.sh [images_per_second] [total_images]
set -euo pipefail
cd "$(dirname "$0")/.."

NS=ai-eye-screening
RATE="${1:-10}"
TOTAL="${2:-1500}"
if command -v kubectl > /dev/null; then K=(kubectl); else K=(minikube kubectl --); fi
kc() { "${K[@]}" "$@"; }

kc -n "$NS" delete job camera-simulator-load --ignore-not-found

# Same pod spec as k8s/camera-simulator/job.yaml, with a higher rate
kc apply -f - <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: camera-simulator-load
  namespace: ${NS}
spec:
  backoffLimit: 1
  ttlSecondsAfterFinished: 600
  template:
    spec:
      restartPolicy: OnFailure
      containers:
        - name: camera-simulator
          image: camera-simulator:latest
          imagePullPolicy: Never
          envFrom:
            - configMapRef: { name: app-config }
            - secretRef: { name: app-secrets }
          env:
            - { name: SAMPLE_DIR, value: /data/sample }
            - { name: RATE, value: "${RATE}" }
            - { name: MAX_EVENTS, value: "${TOTAL}" }
          volumeMounts:
            - { name: samples, mountPath: /data/sample, readOnly: true }
      volumes:
        - name: samples
          hostPath: { path: /data/sample, type: Directory }
EOF

# More consumers so the API, not the processor, is the bottleneck (3 = topic partitions)
kc -n "$NS" scale deployment/stream-processor --replicas=3

echo
echo "Peak started: ${RATE} images/s, ${TOTAL} images. Watching the autoscaler (Ctrl+C to stop watching):"
kc -n "$NS" get hpa inference-api --watch
