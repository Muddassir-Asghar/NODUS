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
#   SERVED_NAME    default nodus-coder            (the name clients ask for; the Evaluator server uses nodus-judge)
#   LOG / PID_FILE default /root/vllm.log, /root/vllm.pid on 18001; /root/vllm-<PORT>.log / .pid otherwise
#   EXTRA_ARGS     extra `vllm serve` arguments
#   COMPACT_JSON   default 1                      (schema-constrained JSON without free whitespace; 0 = the session-1 command)
#   TRANSFORMERS_VERSION  unset                    (pin transformers; setup_pod_v2.sh sets it per server)
#
# Two servers on one GPU (agents v2, the Evaluator on a second model family): see setup_pod_v2.sh,
# which runs this script twice with different MODEL / PORT / SERVED_NAME / GPU_UTIL.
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
SERVED_NAME="${SERVED_NAME:-nodus-coder}"
VENV=/root/venv
if [[ "$PORT" == "18001" ]]; then
  LOG="${LOG:-/root/vllm.log}"; PID_FILE="${PID_FILE:-/root/vllm.pid}"
else
  LOG="${LOG:-/root/vllm-$PORT.log}"; PID_FILE="${PID_FILE:-/root/vllm-$PORT.pid}"
fi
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
# transformers is not pinned by vLLM (it asks for >= 5.5.3), so a fresh install takes the newest release.
# vLLM 0.28.0's Pixtral code (Mistral Small 3.x) imports PixtralRotaryEmbedding, which transformers
# renamed in 5.17.0; setup_pod_v2.sh pins a version per server (README_RUN §11)
if [[ -n "${TRANSFORMERS_VERSION:-}" ]] && \
   ! "$VENV/bin/python" -c "import importlib.metadata as m,sys; sys.exit(m.version('transformers') != '$TRANSFORMERS_VERSION')" 2>/dev/null; then
  say "pinning transformers==$TRANSFORMERS_VERSION"
  "$VENV/bin/pip" install -q "transformers==$TRANSFORMERS_VERSION"
fi
# ninja: kernels are JIT-compiled during warm-up; it must be on PATH, not just in the venv
[[ -x "$VENV/bin/ninja" ]] || "$VENV/bin/pip" install -q ninja
export PATH="$VENV/bin:$PATH"
say "vllm $("$VENV/bin/python" -c 'import vllm; print(vllm.__version__)'), transformers $("$VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("transformers"))')"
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
  # (also the int4 build RedHatAI/Qwen3.8-27B-INT4: same architecture)
  if [[ "$MODEL" == */Qwen3.* ]]; then
    ARGS+=(--language-model-only --mamba-cache-mode align --max-num-seqs "$MAX_SEQS")
  fi
  # Mistral Small / Devstral: Mistral's tokenizer and params.json, as their model cards serve them.
  # --load-format mistral only for weights in Mistral's own layout (consolidated*.safetensors, e.g.
  # RedHatAI/...-2506-FP8); the w4a16 builds ship Hugging Face shards (model-*.safetensors) and their
  # card serves them without it. No images are ever sent: no memory reserved for image inputs.
  if [[ "$MODEL" == *Mistral-Small* || "$MODEL" == *Devstral* ]]; then
    ARGS+=(--tokenizer-mode mistral --config-format mistral)
    if compgen -G "$HF_HOME/hub/models--${MODEL//\//--}/snapshots/*/consolidated*.safetensors" >/dev/null; then
      ARGS+=(--load-format mistral)
    fi
    ARGS+=(--limit-mm-per-prompt '{"image":0}' --max-num-seqs "$MAX_SEQS")
  fi
  # Compact JSON for every server (default on; COMPACT_JSON=0 for the session-1 coder command).
  # Under a JSON schema both models can stop writing after a field and emit whitespace until
  # max_tokens, because the grammar allows any whitespace between tokens (2026-12-05: Mistral
  # diagnoses of 2,000 tokens of spaces; Qwen "\r " repeated to the cap on 1 of ~15 diagnoses).
  # Only schema-constrained answers (plans, critiques, verdicts, diagnoses, cases) are affected.
  if [[ "${COMPACT_JSON:-1}" == "1" ]]; then
    ARGS+=(--structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}')
  fi
  [[ -n "$API_KEY" ]] && ARGS+=(--api-key "$API_KEY")
  # shellcheck disable=SC2206
  [[ -n "$EXTRA_ARGS" ]] && ARGS+=($EXTRA_ARGS)
  echo "vllm ${ARGS[*]}"
  START_TS=$(date +%s)
  nohup "$VENV/bin/vllm" "${ARGS[@]}" >"$LOG" 2>&1 &
  echo $! > "$PID_FILE"
fi

# 4. readiness ------------------------------------------------------------------------
say "waiting for the server (up to 15 min)"
AUTH=()
[[ -n "$API_KEY" ]] && AUTH=(-H "Authorization: Bearer $API_KEY")
for _ in $(seq 1 180); do
  if is_vllm; then
    curl -sf "${AUTH[@]}" "http://127.0.0.1:$PORT/v1/models" >"/tmp/models-$PORT.json"
    say "ready on 127.0.0.1:$PORT${START_TS:+ after $(( $(date +%s) - START_TS )) s}"
    "$VENV/bin/python" -c "import json; print('served:', [m['id'] for m in json.load(open('/tmp/models-$PORT.json'))['data']])"
    echo "model: $MODEL  vllm: $VLLM_VERSION  max_len: $MAX_LEN"
    df -h / | tail -1
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
    exit 0
  fi
  if [[ -f "$PID_FILE" ]] && ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "vllm exited during start-up; last log lines:" >&2
    tail -40 "$LOG" >&2
    exit 1
  fi
  sleep 5
done
echo "timed out waiting for the server; see $LOG" >&2
exit 1
