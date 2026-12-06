#!/usr/bin/env bash
# Remove the whole platform from the cluster (images and minikube itself are kept).
# Usage: ./scripts/teardown.sh
set -euo pipefail

if command -v kubectl > /dev/null; then K=(kubectl); else K=(minikube kubectl --); fi

"${K[@]}" delete namespace ai-eye-screening --ignore-not-found --wait

cat <<'EOF'
Namespace deleted.
  minikube stop     # pause the cluster (frees CPU and RAM)
  minikube delete   # remove the cluster entirely
EOF
