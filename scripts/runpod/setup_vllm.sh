#!/usr/bin/env bash
# ==============================================================================
# Nodus - bring up the vLLM server on a fresh RunPod pod (scripts/runpod/setup_vllm.sh)
#
# The pod's container disk is cleared when the pod stops, so this script does everything from
# scratch: venv, vLLM, model download, server start, readiness check. Safe to re-run: finished
# steps are skipped, a running server is left alone.
#
# Run ON THE POD (copy it over first):
#   scp -P "$RUNPOD_SSH_PORT" -i ~/.ssh/id_ed25519_runpod scripts/runpod/setup_vllm.sh root@"$RUNPOD_SSH_HOST":/root/
#   ssh ... 'bash /root/setup_vllm.sh'
#
# Environment (all optional):
#   MODEL          default Qwen/Qwen3.8-27B-FP8   (fallback: Qwen/Qwen2.5-Coder-14B-Instruct)
#   VLLM_VERSION   default 0.28.0                 (pinned: structured outputs and defaults change between versions)
#   MAX_LEN        default 32768
#   GPU_UTIL       default 0.90
#   MAX_SEQS       default 16                     (concurrent sequences; Qwen3.x hybrid models only)
#   PORT           default 18001                  (the RunPod template's nginx already holds 8001,
#                                                  8081, 3001, 7270, 7861 and 9091)
#   HOST           default 127.0.0.1             (reach it through the SSH tunnel; 0.0.0.0 only with API_KEY)
#   API_KEY        unset                          (required when HOST is not loopback)
#   EXTRA_ARGS     extra `vllm serve` arguments
# ==============================================================================
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3.8-27B-FP8}"
VLLM_VERSION="${VLLM_VERSION:-0.28.0}"
MAX_LEN="${MAX_LEN:-32768}"
GPU_UTIL="${GPU_UTIL:-0.90}"
MAX_SEQS="${MAX_SEQS:-16}"
PORT="${PORT:-18001}"
HOST="${HOST:-127.0.0.1}"
API_KEY="${API_KEY:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
SERVED_NAME="nodus-coder"
VENV=/root/venv
LOG=/root/vllm.log
export HF_HOME=/root/hf
export PIP_NO_CACHE_DIR=1
export HF_HUB_ENABLE_HF_TRANSFER=1

say() { echo -e "\n[$(date '+%H:%M:%S')] $*"; }
# true only if a vLLM (OpenAI-compatible) server answers on PORT - not just any web server
is_vllm() {
  local auth=()
  [[ -n "$API_KEY" ]] && auth=(-H "Authorization: Bearer $API_KEY")
  curl -sf "${auth[@]}" "http://127.0.0.1:$PORT/v1/models" 2>/dev/null \
    | python3 -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if d.get('data') else 1)" 2>/dev/null
}
if ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$PORT\$" && ! is_vllm; then
  echo "port $PORT is taken by something that is not vLLM; pick another PORT" >&2
  exit 2
fi

if [[ "$HOST" != "127.0.0.1" && -z "$API_KEY" ]]; then
  echo "HOST=$HOST exposes the server: set API_KEY as well." >&2
  exit 2
fi

# 1. venv + vLLM ----------------------------------------------------------------
if [[ ! -x "$VENV/bin/vllm" ]] || ! "$VENV/bin/python" -c "import vllm,sys; sys.exit(vllm.__version__ != '$VLLM_VERSION')" 2>/dev/null; then
  say "installing vllm==$VLLM_VERSION into $VENV"
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q "vllm==$VLLM_VERSION" huggingface_hub hf_transfer
fi
# ninja: kernels are JIT-compiled during warm-up; it must be on PATH, not just in the venv
[[ -x "$VENV/bin/ninja" ]] || "$VENV/bin/pip" install -q ninja
export PATH="$VENV/bin:$PATH"
say "vllm $("$VENV/bin/python" -c 'import vllm; print(vllm.__version__)')"
df -h / | tail -1

# 2. model ------------------------------------------------------------------------
say "downloading $MODEL into $HF_HOME (skips files already present)"
"$VENV/bin/hf" download "$MODEL" --quiet >/dev/null
du -sh "$HF_HOME" | cut -f1 | sed 's/^/model cache: /'
df -h / | tail -1

# 3. server -------------------------------------------------------------------------
if is_vllm; then
  say "vLLM is already answering on port $PORT; leaving it running"
else
  say "starting vllm serve on $HOST:$PORT (log: $LOG)"
  ARGS=(serve "$MODEL" --host "$HOST" --port "$PORT" --served-model-name "$SERVED_NAME"
        --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_UTIL" --enable-prefix-caching
        --enable-prompt-tokens-details)   # usage.prompt_tokens_details.cached_tokens (prefix-cache hits)
  # Qwen3.x checkpoints are hybrid (Gated DeltaNet + attention) with a vision tower:
  #  --language-model-only  text only; otherwise start-up dies profiling a dummy image
  #  --mamba-cache-mode align  lets prefix caching reuse the recurrent state of shared prefixes
  #  --max-num-seqs  each running sequence holds one recurrent-state block; the default 256 does
  #                  not fit next to 32k context (202 blocks on an A40). The benchmark runs 4 at once.
  if [[ "$MODEL" == Qwen/Qwen3.* ]]; then
    ARGS+=(--language-model-only --mamba-cache-mode align --max-num-seqs "$MAX_SEQS")
  fi
  [[ -n "$API_KEY" ]] && ARGS+=(--api-key "$API_KEY")
  # shellcheck disable=SC2206
  [[ -n "$EXTRA_ARGS" ]] && ARGS+=($EXTRA_ARGS)
  echo "vllm ${ARGS[*]}"
  START_TS=$(date +%s)
  nohup "$VENV/bin/vllm" "${ARGS[@]}" >"$LOG" 2>&1 &
  echo $! > /root/vllm.pid
fi

# 4. readiness ------------------------------------------------------------------------
say "waiting for the server (up to 15 min)"
AUTH=()
[[ -n "$API_KEY" ]] && AUTH=(-H "Authorization: Bearer $API_KEY")
for _ in $(seq 1 180); do
  if is_vllm; then
    curl -sf "${AUTH[@]}" "http://127.0.0.1:$PORT/v1/models" >/tmp/models.json
    say "ready on 127.0.0.1:$PORT${START_TS:+ after $(( $(date +%s) - START_TS )) s}"
    "$VENV/bin/python" -c "import json; print('served:', [m['id'] for m in json.load(open('/tmp/models.json'))['data']])"
    echo "model: $MODEL  vllm: $VLLM_VERSION  max_len: $MAX_LEN"
    df -h / | tail -1
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
    exit 0
  fi
  if [[ -f /root/vllm.pid ]] && ! kill -0 "$(cat /root/vllm.pid)" 2>/dev/null; then
    echo "vllm exited during start-up; last log lines:" >&2
    tail -40 "$LOG" >&2
    exit 1
  fi
  sleep 5
done
echo "timed out waiting for the server; see $LOG" >&2
exit 1
