#!/usr/bin/env bash
# ==============================================================================
# Nodus - SSH tunnel from the laptop (WSL) to the vLLM server on the RunPod pod
# (scripts/runpod/tunnel.sh)
#
# Makes the pod's 127.0.0.1:18001 (vLLM) reachable as localhost:8001 on this machine, so the API uses
#   NODUS_LLM_BACKEND=openai NODUS_LLM_BASE_URL=http://127.0.0.1:8001/v1
#
# The pod address is NOT stored in the repository. Take it from the pod's Connect panel
# ("SSH over exposed TCP") and export it, e.g. in ~/.nodus_runpod (sourced if present):
#   export RUNPOD_SSH_HOST=<ip>  RUNPOD_SSH_PORT=<port>
#
# Usage:  scripts/runpod/tunnel.sh            # foreground; Ctrl+C closes the tunnel
#         scripts/runpod/tunnel.sh --check    # open, test /v1/models, close
# ==============================================================================
set -euo pipefail

[[ -f "$HOME/.nodus_runpod" ]] && source "$HOME/.nodus_runpod"
: "${RUNPOD_SSH_HOST:?set RUNPOD_SSH_HOST (pod IP from the Connect panel)}"
: "${RUNPOD_SSH_PORT:?set RUNPOD_SSH_PORT (pod SSH port from the Connect panel)}"
KEY="${RUNPOD_SSH_KEY:-$HOME/.ssh/id_ed25519_runpod}"
LOCAL_PORT="${LOCAL_PORT:-8001}"
REMOTE_PORT="${REMOTE_PORT:-18001}"     # vLLM's port on the pod (setup_vllm.sh PORT); 8001 there is RunPod's nginx

SSH_ARGS=(-i "$KEY" -p "$RUNPOD_SSH_PORT" -N
          -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}"
          -o ServerAliveInterval=30 -o ServerAliveCountMax=3
          -o ExitOnForwardFailure=yes -o BatchMode=yes
          "root@${RUNPOD_SSH_HOST}")

if [[ "${1:-}" == "--check" ]]; then
  ssh "${SSH_ARGS[@]}" &
  PID=$!
  trap 'kill $PID 2>/dev/null || true' EXIT
  for _ in $(seq 1 20); do
    if curl -sf "http://127.0.0.1:${LOCAL_PORT}/v1/models"; then
      echo; echo "tunnel ok: http://127.0.0.1:${LOCAL_PORT}/v1"
      exit 0
    fi
    sleep 1
  done
  echo "tunnel opened but the server did not answer on the pod's port ${REMOTE_PORT}" >&2
  exit 1
fi

echo "forwarding 127.0.0.1:${LOCAL_PORT} -> pod 127.0.0.1:${REMOTE_PORT} (Ctrl+C to close)"
exec ssh "${SSH_ARGS[@]}"
