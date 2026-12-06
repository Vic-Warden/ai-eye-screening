#!/usr/bin/env bash
# One-command demo: cluster, deployment, dashboard, live screening, autoscaling peak.
# Pauses before each part: press Enter when the speaker reaches it (live or recorded).
# Usage: ./scripts/demo.sh [images_per_second] [total_images]   (Docker Desktop running)
set -euo pipefail
cd "$(dirname "$0")/.."

NS=ai-eye-screening
RATE="${1:-10}"
TOTAL="${2:-1500}"
PORT="${PORT:-3000}"
URL="http://localhost:${PORT}/d/screening-overview?kiosk"
if command -v kubectl > /dev/null; then K=(kubectl); else K=(minikube kubectl --); fi
kc() { "${K[@]}" "$@"; }

step() { printf '\n\033[1m==> %s\033[0m\n' "$1"; }
fail() { printf '\nERROR: %s\n' "$1" >&2; exit 1; }
pause() { printf '\n\033[1m>>> %s\033[0m ' "$1"; read -r _; }

open_url() {
  if command -v open > /dev/null; then open "$1"                       # macOS
  elif command -v wslview > /dev/null; then wslview "$1"               # WSL
  elif command -v xdg-open > /dev/null; then xdg-open "$1" > /dev/null 2>&1
  else echo "Open this page in your browser: $1"; fi
}

# Stop the dashboard tunnel whenever the script exits
PF_PID=""
cleanup() { [ -n "$PF_PID" ] && kill "$PF_PID" 2> /dev/null || true; }
trap cleanup EXIT

# ---------- 1. Prerequisites ----------
step "Checking prerequisites"
command -v docker > /dev/null || fail "docker not found: install Docker Desktop"
docker info > /dev/null 2>&1 || fail "Docker is not running: open Docker Desktop, wait until it is ready, then retry"
command -v minikube > /dev/null || fail "minikube not found (Mac: brew install minikube)"
echo "OK"

# ---------- 2. Cluster ----------
step "Preparing the Kubernetes cluster"
HOST_STATE="$(minikube status --format '{{.Host}}' 2> /dev/null || true)"
if [ "$HOST_STATE" = "Stopped" ]; then
  echo "Cluster exists but is stopped: starting it"
  minikube start
fi
if minikube status > /dev/null 2>&1 && minikube image ls 2> /dev/null | grep -q "inference-api:latest"; then
  echo "Cluster ready with images loaded: skipping setup"
else
  echo "First run: full setup (about 10 minutes)"
  ./scripts/setup-cluster.sh
fi

# ---------- 3. Fresh deployment ----------
step "Removing any previous run (clean dashboard)"
kc delete namespace "$NS" --ignore-not-found --wait

step "Deploying the platform"
./scripts/deploy.sh

step "Waiting for the warm-up images, then emptying the results"
kc -n "$NS" wait --for=condition=complete job/camera-simulator --timeout=300s
sleep 5
# shellcheck disable=SC2016  # variables expand inside the Postgres container
kc -n "$NS" exec deploy/postgres -- sh -c \
  'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -q -c "TRUNCATE screenings, daily_stats;"'
echo "Dashboard reset to 0"

# ---------- 4. Dashboard ----------
step "Opening the dashboard"
kc -n "$NS" port-forward svc/grafana "${PORT}:3000" > /dev/null 2>&1 &
PF_PID=$!
for _ in $(seq 1 30); do
  curl -fs "http://localhost:${PORT}/api/health" > /dev/null 2>&1 && break
  sleep 1
done
curl -fs "http://localhost:${PORT}/api/health" > /dev/null 2>&1 \
  || fail "dashboard not reachable on port ${PORT} (try: PORT=3001 ./scripts/demo.sh)"
open_url "$URL"
echo "Dashboard: $URL"

# ---------- 5. Live screening ----------
pause "READY. Press Enter to send 20 images (live demo starts here)..."
kc -n "$NS" delete job camera-simulator --ignore-not-found > /dev/null
kc apply -f k8s/camera-simulator/job.yaml > /dev/null
echo "Sending 20 images (1 per second): watch the dashboard"
kc -n "$NS" wait --for=condition=complete job/camera-simulator --timeout=300s > /dev/null
sleep 5
echo "Done: 20 images graded"

# ---------- 6. Autoscaling peak ----------
pause "Press Enter to start the peak (${RATE} images/s, ${TOTAL} images)..."
NO_WATCH=1 ./scripts/load-test.sh "$RATE" "$TOTAL" > /dev/null
echo "Peak started. Inference API autoscaler (target CPU 30%):"
printf '\n  %-6s  %-8s  %s\n' "TIME" "CPU" "PODS"

START=$(date +%s)
MAX=0
while true; do
  NOW=$(( $(date +%s) - START ))
  PODS="$(kc -n "$NS" get hpa inference-api -o jsonpath='{.status.currentReplicas}' 2> /dev/null || true)"
  CPU="$(kc -n "$NS" get hpa inference-api -o jsonpath='{.status.currentMetrics[0].resource.current.averageUtilization}' 2> /dev/null || true)"
  PODS="${PODS:-?}"; CPU="${CPU:-?}"
  printf '  %02d:%02d   %-8s  %s\n' $((NOW / 60)) $((NOW % 60)) "${CPU}%" "$PODS"
  if [[ "$PODS" =~ ^[0-9]+$ ]]; then
    [ "$PODS" -gt "$MAX" ] && MAX="$PODS"
    # Scaled out, then back to the minimum: the demo is complete
    if [ "$MAX" -gt 2 ] && [ "$PODS" -le 2 ]; then
      echo; echo "Autoscaling complete: 2 -> ${MAX} -> 2 pods"; break
    fi
  fi
  [ "$NOW" -ge 900 ] && { echo; echo "Stopped watching after 15 minutes"; break; }
  sleep 10
done

# ---------- 7. Cleanup ----------
pause "Demo finished. Press Enter to shut everything down (or Ctrl+C to keep the cluster running)..."
cleanup
./scripts/teardown.sh > /dev/null
minikube stop
echo; echo "All stopped. Relaunch anytime with ./scripts/demo.sh"
