#!/usr/bin/env bash
# ==============================================================================
# Nodus - SSH tunnel from the laptop (WSL) to the vLLM server(s) on RunPod (scripts/runpod/tunnel.sh)
#
# Makes the pod's 127.0.0.1:18001 (vLLM) reachable as localhost:8001 on this machine, so the API uses
#   NODUS_LLM_BACKEND=openai NODUS_LLM_BASE_URL=http://127.0.0.1:8001/v1
#
# The pod addresses are NOT stored in the repository. Take them from each pod's Connect panel
# ("SSH over exposed TCP") and export them, e.g. in ~/.nodus_runpod (sourced if present):
#   export RUNPOD_SSH_HOST=<ip>  RUNPOD_SSH_PORT=<port>                 # the coder pod (or the only pod)
#   export RUNPOD_JUDGE_SSH_HOST=<ip>  RUNPOD_JUDGE_SSH_PORT=<port>     # the Evaluator pod (two-pod setup)
#
# Usage:  scripts/runpod/tunnel.sh            # foreground; Ctrl+C closes the tunnel
#         scripts/runpod/tunnel.sh --check    # open, test /v1/models, close
#         scripts/runpod/tunnel.sh --two [--check]
#             agents v2 (setup_pod_v2.sh): also 127.0.0.1:8002 -> the Evaluator server's 18002, on the
#             Evaluator pod if RUNPOD_JUDGE_SSH_HOST is set, otherwise on the same pod; used with
#             NODUS_LLM_EVALUATOR_BASE_URL=http://127.0.0.1:8002/v1 NODUS_LLM_EVALUATOR_MODEL=nodus-judge
# ==============================================================================
set -euo pipefail

[[ -f "$HOME/.nodus_runpod" ]] && source "$HOME/.nodus_runpod"
: "${RUNPOD_SSH_HOST:?set RUNPOD_SSH_HOST (pod IP from the Connect panel)}"
: "${RUNPOD_SSH_PORT:?set RUNPOD_SSH_PORT (pod SSH port from the Connect panel)}"
KEY="${RUNPOD_SSH_KEY:-$HOME/.ssh/id_ed25519_runpod}"
JUDGE_KEY="${RUNPOD_JUDGE_SSH_KEY:-$KEY}"
LOCAL_PORT="${LOCAL_PORT:-8001}"
REMOTE_PORT="${REMOTE_PORT:-18001}"     # vLLM's port on the pod (setup_vllm.sh PORT); 8001 there is RunPod's nginx
JUDGE_LOCAL_PORT="${JUDGE_LOCAL_PORT:-8002}"
JUDGE_REMOTE_PORT="${JUDGE_REMOTE_PORT:-18002}"

TWO=0
if [[ "${1:-}" == "--two" ]]; then
  TWO=1
  shift
fi
SPLIT=0
if (( TWO )) && [[ -n "${RUNPOD_JUDGE_SSH_HOST:-}" ]]; then
  : "${RUNPOD_JUDGE_SSH_PORT:?set RUNPOD_JUDGE_SSH_PORT (SSH port of the Evaluator pod)}"
  SPLIT=1
fi

COMMON=(-N -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -o BatchMode=yes)
CODER_FWD=(-L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}")
JUDGE_FWD=(-L "127.0.0.1:${JUDGE_LOCAL_PORT}:127.0.0.1:${JUDGE_REMOTE_PORT}")
if (( TWO && ! SPLIT )); then
  CODER_FWD+=("${JUDGE_FWD[@]}")                 # one pod serves both: one connection, two forwards
fi
SSH_CODER=(ssh -i "$KEY" -p "$RUNPOD_SSH_PORT" "${COMMON[@]}" "${CODER_FWD[@]}" "root@${RUNPOD_SSH_HOST}")
SSH_JUDGE=()
if (( SPLIT )); then
  SSH_JUDGE=(ssh -i "$JUDGE_KEY" -p "$RUNPOD_JUDGE_SSH_PORT" "${COMMON[@]}" "${JUDGE_FWD[@]}"
             "root@${RUNPOD_JUDGE_SSH_HOST}")
fi

PIDS=()
start() {
  "${SSH_CODER[@]}" &
  PIDS+=($!)
  if (( SPLIT )); then
    "${SSH_JUDGE[@]}" &
    PIDS+=($!)
  fi
}
stop() {
  for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done
}

if [[ "${1:-}" == "--check" ]]; then
  start
  trap stop EXIT
  ports=("$LOCAL_PORT")
  (( TWO )) && ports+=("$JUDGE_LOCAL_PORT")
  for p in "${ports[@]}"; do
    ok=0
    for _ in $(seq 1 20); do
      if curl -sf "http://127.0.0.1:${p}/v1/models"; then
        echo; echo "tunnel ok: http://127.0.0.1:${p}/v1"
        ok=1
        break
      fi
      sleep 1
    done
    if (( ! ok )); then
      echo "tunnel opened but no server answered on local port ${p}" >&2
      exit 1
    fi
  done
  exit 0
fi

msg="forwarding 127.0.0.1:${LOCAL_PORT} -> ${RUNPOD_SSH_HOST} 127.0.0.1:${REMOTE_PORT}"
if (( SPLIT )); then
  msg+=" and 127.0.0.1:${JUDGE_LOCAL_PORT} -> ${RUNPOD_JUDGE_SSH_HOST} 127.0.0.1:${JUDGE_REMOTE_PORT}"
elif (( TWO )); then
  msg+=" and 127.0.0.1:${JUDGE_LOCAL_PORT} -> 127.0.0.1:${JUDGE_REMOTE_PORT} on the same pod"
fi
echo "$msg (Ctrl+C to close)"
if (( ! SPLIT )); then
  exec "${SSH_CODER[@]}"
fi
# two pods: if either connection drops, close the other too and fail, so a half-open tunnel is never
# mistaken for a working one (the benchmark's preflight then reports which endpoint is unreachable)
start
trap stop EXIT INT TERM
set +e
wait -n "${PIDS[@]}"
rc=$?
echo "a tunnel connection closed (exit $rc); closing the other" >&2
exit "$rc"
