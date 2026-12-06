#!/usr/bin/env bash
# ==============================================================================
# Nodus - agents v2 servers: the coder and the Evaluator (scripts/runpod/setup_pod_v2.sh)
#
#   port 18001  nodus-coder  Programmer + Architect (+ Characterizer): Qwen3.8-27B
#   port 18002  nodus-judge  Evaluator: a model of a different family (instructions_agents_v2.md M1)
#
# Profiles (instructions_agents_v2.md §6.3 and deviation D3). Memory figures are ESTIMATES until the
# go/no-go measures them (§6.4); override GPU_UTIL_CODER / GPU_UTIL_JUDGE if a server does not fit.
#
#   SPLIT (two pods, one server each; used since D3)  run once per pod with ROLE=coder or ROLE=judge
#       coder pod (A40 48 GB)  Qwen/Qwen3.8-27B-FP8 at 0.90: exactly the Iteration 2 server
#       judge pod (24 GB card) RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-quantized.w4a16 at 0.90
#   P2 (one A100 80 GB, both servers)  coder Qwen/Qwen3.8-27B-FP8 at 0.50,
#                                      judge RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8 at 0.42
#   P1 (one A40 48 GB, both servers)   coder RedHatAI/Qwen3.8-27B-INT4, judge an int4 build; needs the
#                                      int4 quality check of §6.4 before it may be used
#
# Run ON THE POD (copy both scripts first):
#   scp -P "$PORT" -i ~/.ssh/id_ed25519_runpod scripts/runpod/setup_vllm.sh scripts/runpod/setup_pod_v2.sh root@"$HOST":/root/
#   ssh ... 'PROFILE=SPLIT ROLE=coder bash /root/setup_pod_v2.sh'      # on the coder pod
#   ssh ... 'PROFILE=SPLIT ROLE=judge bash /root/setup_pod_v2.sh'      # on the Evaluator pod
#   ssh ... 'PROFILE=P2 bash /root/setup_pod_v2.sh'                    # one pod, both servers
#
# Environment (optional): PROFILE (SPLIT | P2 | P1), ROLE (SPLIT only), CODER_MODEL, JUDGE_MODEL,
# GPU_UTIL_CODER, GPU_UTIL_JUDGE, MAX_LEN_CODER (32768), MAX_LEN_JUDGE (32768), API_KEY.
# Then on the laptop: scripts/runpod/tunnel.sh --two  (8001 -> coder 18001, 8002 -> judge 18002; with
# RUNPOD_JUDGE_SSH_HOST / RUNPOD_JUDGE_SSH_PORT set, 8002 goes to the Evaluator pod) and
#   NODUS_LLM_EVALUATOR_BASE_URL=http://127.0.0.1:8002/v1 NODUS_LLM_EVALUATOR_MODEL=nodus-judge
# ==============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROFILE="${PROFILE:-SPLIT}"

# transformers per server: the coder keeps the version it ran with in session 1 (5.26.0); Mistral
# Small 3.x needs <= 5.16.1 under vLLM 0.28.0 (PixtralRotaryEmbedding was renamed in 5.17.0)
coder() {
  MODEL="$CODER_MODEL" PORT=18001 SERVED_NAME=nodus-coder GPU_UTIL="$GPU_UTIL_CODER" \
    TRANSFORMERS_VERSION="${TRANSFORMERS_CODER:-5.26.0}" \
    MAX_LEN="${MAX_LEN_CODER:-32768}" bash "$HERE/setup_vllm.sh"
}
judge() {
  MODEL="$JUDGE_MODEL" PORT=18002 SERVED_NAME=nodus-judge GPU_UTIL="$GPU_UTIL_JUDGE" \
    TRANSFORMERS_VERSION="${TRANSFORMERS_JUDGE:-5.16.1}" \
    MAX_LEN="${MAX_LEN_JUDGE:-32768}" bash "$HERE/setup_vllm.sh"
}
report() {
  echo
  echo "KV cache per server (record these in README_RUN, go/no-go §6.4):"
  grep -h -E "Model loading took|GPU KV cache size|Maximum concurrency" /root/vllm.log /root/vllm-18002.log 2>/dev/null | tail -6 || true
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
}

case "$PROFILE" in
  SPLIT)
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    case "${ROLE:-}" in
      coder)
        CODER_MODEL="${CODER_MODEL:-Qwen/Qwen3.8-27B-FP8}"
        GPU_UTIL_CODER="${GPU_UTIL_CODER:-0.90}"
        echo "profile SPLIT, coder pod: $CODER_MODEL ($GPU_UTIL_CODER)"
        coder ;;
      judge)
        JUDGE_MODEL="${JUDGE_MODEL:-RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-quantized.w4a16}"
        GPU_UTIL_JUDGE="${GPU_UTIL_JUDGE:-0.90}"
        echo "profile SPLIT, Evaluator pod: $JUDGE_MODEL ($GPU_UTIL_JUDGE)"
        judge ;;
      *) echo "PROFILE=SPLIT needs ROLE=coder (the A40 pod) or ROLE=judge (the Evaluator pod)" >&2; exit 2 ;;
    esac
    report
    exit 0
    ;;
  P2)
    CODER_MODEL="${CODER_MODEL:-Qwen/Qwen3.8-27B-FP8}"
    JUDGE_MODEL="${JUDGE_MODEL:-RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8}"
    GPU_UTIL_CODER="${GPU_UTIL_CODER:-0.50}"
    GPU_UTIL_JUDGE="${GPU_UTIL_JUDGE:-0.42}"
    ;;
  P1)
    CODER_MODEL="${CODER_MODEL:-RedHatAI/Qwen3.8-27B-INT4}"
    : "${JUDGE_MODEL:?P1 needs JUDGE_MODEL (an int4 build of the chosen Evaluator, e.g. RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-quantized.w4a16)}"
    GPU_UTIL_CODER="${GPU_UTIL_CODER:-0.50}"
    GPU_UTIL_JUDGE="${GPU_UTIL_JUDGE:-0.40}"
    ;;
  *) echo "PROFILE must be SPLIT, P2 or P1" >&2; exit 2 ;;
esac

total=$(python3 -c "print(round(${GPU_UTIL_CODER} + ${GPU_UTIL_JUDGE}, 2))")
if python3 -c "import sys; sys.exit(0 if ${GPU_UTIL_CODER} + ${GPU_UTIL_JUDGE} <= 0.95 else 1)"; then :; else
  echo "GPU_UTIL_CODER + GPU_UTIL_JUDGE = $total > 0.95: the two servers would not fit" >&2
  exit 2
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "profile $PROFILE: coder $CODER_MODEL ($GPU_UTIL_CODER), judge $JUDGE_MODEL ($GPU_UTIL_JUDGE)"

# each server is given its fraction of the GPU's total memory (--gpu-memory-utilization), and vLLM
# refuses to start when that much is not free; so the coder starts first and the judge must fit beside it
coder
judge
report
