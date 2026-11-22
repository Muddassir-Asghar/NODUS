#!/usr/bin/env bash
# ==============================================================================
# Nodus - end-to-end corpus / training / evaluation pipeline (run_pipeline.sh)
#
#   1 fetch      clone repositories + PySmell subjects (+ lock file)      [network]
#   2 oracle     Auto-Oracle labels: 'remap' (default, seconds) or 'full'   [CPU]
#   3 graphs     build CPGs  (--backend python | joern)                    [CPU]
#   4 labels     project labels + leakage-free splits                      [CPU]
#   5 embed      TF-IDF/SVD node features (fit on training files only)     [CPU]
#   6 baselines  non-graph baselines on the same splits                    [CPU]
#   7 train      NodusGNN, one run per seed, held-out test/expert eval     [GPU]
#   8 report     token accounting on samples/ + report / figures           [CPU*]
#
# Usage examples
#   ./run_pipeline.sh --to 6                       # everything that needs no GPU
#   ./run_pipeline.sh --from 7 --seeds "42 43 44"  # training + report later
#   ./run_pipeline.sh --from 4 --to 7 --run-name repo_holdout --split-mode repo \
#        --test-repos scipy --val-repos ipython --seeds "42 43 44"
#   ./run_pipeline.sh --from 3 --to 7 --backend joern --run-name joern --seeds "42 43 44"
#
# --run-name NAME keeps an experiment apart from the served model: graphs (if built in step 3),
# labels, embeddings, weights and baselines go to data/runs/NAME/, src/gnn/weights/runs/NAME/
# and reports/runs/NAME/; best_model.pth and reports/ are left untouched (step 8 is skipped).
# --design-labels adds the rule-based design smells (src/data_prep/design_rules.py) in step 2;
# off by default (no expert-split gain, see README_RUN.md), and step 2 then removes them.
#
# Phase-4 artifacts are never mixed with new ones: on the first schema-v2 run the old
# data/{processed,labeled,embedded} move to data/_phase4_legacy/ and the old weights to
# src/gnn/weights/phase4_legacy/.
# ==============================================================================
set -euo pipefail

FROM=1; TO=8
BACKEND="python"
ORACLE_MODE="remap"
SPLIT_MODE="graph"
TEST_REPOS=""; VAL_REPOS=""
SEEDS="42"
JOERN_WORKERS=4
JOERN_HEAP=2500M
EXTRA_TRAIN_ARGS=""
RUN_NAME=""
DESIGN_LABELS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --to) TO="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --oracle) ORACLE_MODE="$2"; shift 2 ;;
    --split-mode) SPLIT_MODE="$2"; shift 2 ;;
    --test-repos) TEST_REPOS="$2"; shift 2 ;;
    --val-repos) VAL_REPOS="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --joern-workers) JOERN_WORKERS="$2"; shift 2 ;;
    --joern-heap) JOERN_HEAP="$2"; shift 2 ;;
    --train-args) EXTRA_TRAIN_ARGS="$2"; shift 2 ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --design-labels) DESIGN_LABELS=1; shift ;;
    -h|--help) sed -n 2,30p "$0"; exit 0 ;;
    *) echo "Unknown option $1"; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
[[ -f venv/bin/activate ]] && source venv/bin/activate
PY="$(command -v python3 || command -v python)"
WEIGHTS=src/gnn/weights
PROCESSED=data/processed; LABELED=data/labeled; EMBEDDED=data/embedded; REPORTS=reports
SERVED_WEIGHTS=$WEIGHTS
if [[ -n "$RUN_NAME" ]]; then
  [[ "$RUN_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bad --run-name"; exit 2; }
  LABELED=data/runs/$RUN_NAME/labeled; EMBEDDED=data/runs/$RUN_NAME/embedded
  WEIGHTS=src/gnn/weights/runs/$RUN_NAME; REPORTS=reports/runs/$RUN_NAME
  # a run that builds its own graphs (step 3) or already has them keeps them apart from data/processed
  if [[ ( $FROM -le 3 && $TO -ge 3 ) || -f data/runs/$RUN_NAME/processed/manifest.json ]]; then
    PROCESSED=data/runs/$RUN_NAME/processed
  fi
  mkdir -p "$LABELED" "$EMBEDDED" "$WEIGHTS" "$REPORTS"
  echo "Run '$RUN_NAME': $PROCESSED, $LABELED, $EMBEDDED, $WEIGHTS, $REPORTS"
fi
step() { [[ $1 -ge $FROM && $1 -le $TO ]]; }
log() { echo -e "\n\033[1;36m[$(date '+%H:%M:%S')] STEP $1: $2\033[0m"; }

archive_legacy() {
  # Phase-4 manifests are plain JSON lists; schema-v2 manifests are objects with "backend".
  if [[ -f data/processed/manifest.json ]] && "$PY" -c "import json,sys; sys.exit(0 if isinstance(json.load(open('data/processed/manifest.json')), list) else 1)"; then
    echo "Archiving Phase-4 graphs to data/_phase4_legacy/ ..."
    mkdir -p data/_phase4_legacy
    for d in processed labeled embedded; do
      [[ -d data/$d ]] && mv "data/$d" "data/_phase4_legacy/$d" && mkdir -p "data/$d" && touch "data/$d/.gitkeep"
    done
  fi
  if [[ -f $SERVED_WEIGHTS/best_model.pth && ! -d $SERVED_WEIGHTS/phase4_legacy ]] && \
     "$PY" -c "import torch,sys; c=torch.load('$SERVED_WEIGHTS/best_model.pth',map_location='cpu',weights_only=False); sys.exit(0 if int(c.get('feature_schema',1))<2 else 1)"; then
    echo "Archiving Phase-4 weights to $SERVED_WEIGHTS/phase4_legacy/ ..."
    mkdir -p "$SERVED_WEIGHTS/phase4_legacy"
    cp -p "$SERVED_WEIGHTS"/best_model.pth "$SERVED_WEIGHTS"/embedder.joblib "$SERVED_WEIGHTS"/train_history.json "$SERVED_WEIGHTS/phase4_legacy/" 2>/dev/null || true
  fi
}

if step 1; then
  log 1 "fetch repositories"
  # current corpus + PySmell subjects at the releases PySmell analysed (version-matched labels)
  "$PY" src/data_prep/fetch_repo.py --include-legacy --pysmell-subjects all
fi

if step 2; then
  log 2 "Auto-Oracle ($ORACLE_MODE)"
  if [[ "$ORACLE_MODE" == "full" ]]; then
    if (( DESIGN_LABELS )); then "$PY" src/data_prep/auto_oracle.py --design-rules
    else "$PY" src/data_prep/auto_oracle.py; fi
  else
    "$PY" src/data_prep/auto_oracle.py --remap
    if (( DESIGN_LABELS )); then "$PY" src/data_prep/auto_oracle.py --design-only
    else "$PY" src/data_prep/auto_oracle.py --drop-design; fi
  fi
fi

if step 3; then
  log 3 "CPG construction ($BACKEND backend)"
  archive_legacy
  if [[ "$BACKEND" == "joern" ]]; then
    export PATH="$HOME/bin/joern/joern-cli:$PATH"
    # batched Joern CPGs, compact per-file export (resumable); staging on the Linux filesystem
    "$PY" src/data_prep/cpg_extractor.py --workers "$JOERN_WORKERS" --heap "$JOERN_HEAP" --tmp-dir "${TMPDIR:-/tmp}"
  fi
  "$PY" src/data_prep/graph_converter.py --backend "$BACKEND" --processed-dir "$PROCESSED"
fi

if step 4; then
  log 4 "label projection + $SPLIT_MODE split"
  ARGS=(--split-mode "$SPLIT_MODE" --processed-dir "$PROCESSED" --out-dir "$LABELED")
  [[ -n "$TEST_REPOS" ]] && ARGS+=(--test-repos $TEST_REPOS)
  [[ -n "$VAL_REPOS" ]] && ARGS+=(--val-repos $VAL_REPOS)
  ls -d data/raw/pysmell@* >/dev/null 2>&1 && ARGS+=(--use-pysmell)
  "$PY" src/gnn/label_mapper.py "${ARGS[@]}"
fi

if step 5; then
  log 5 "node embeddings"
  archive_legacy
  "$PY" src/gnn/embedder.py --fit-on train --in-dir "$LABELED" --out-dir "$EMBEDDED" \
      --embedder-path "$WEIGHTS/embedder.joblib"
fi

if step 6; then
  log 6 "non-graph baselines (CPU)"
  CUDA_VISIBLE_DEVICES="" "$PY" src/evaluation/baselines.py --data-dir "$EMBEDDED" \
      --out-json "$REPORTS/baselines.json" --out-md "$REPORTS/baselines.md"
fi

if step 7; then
  log 7 "GNN training (seeds: $SEEDS)"
  archive_legacy
  rm -f "$WEIGHTS"/eval_results_seed*.json
  for s in $SEEDS; do
    # shellcheck disable=SC2086
    "$PY" src/gnn/train.py --seed "$s" --weights "$WEIGHTS/model_seed$s.pth" \
        --data-dir "$EMBEDDED" --labeled-manifest "$LABELED/manifest.json" \
        --embedder-path "$WEIGHTS/embedder.joblib" $EXTRA_TRAIN_ARGS
    cp "$WEIGHTS/train_history.json" "$WEIGHTS/train_history_seed$s.json"
  done
  # serve the run with the best validation AP
  BEST=$("$PY" - "$WEIGHTS" $SEEDS <<'PYEOF'
import json, sys
w, seeds = sys.argv[1], sys.argv[2:]
best = max(seeds, key=lambda s: json.load(open(f"{w}/eval_results_seed{s}.json"))["val"].get("ap", -1))
print(best)
PYEOF
)
  cp "$WEIGHTS/model_seed$BEST.pth" "$WEIGHTS/best_model.pth"
  cp "$WEIGHTS/train_history_seed$BEST.json" "$WEIGHTS/train_history.json"
  echo "best_model.pth <- seed $BEST (highest validation AP)"
fi

if step 8 && [[ -n "$RUN_NAME" ]]; then
  echo "Step 8 skipped for named run '$RUN_NAME' (it reports on the served model)."
elif step 8; then
  log 8 "evaluation report"
  "$PY" src/evaluation/evaluate_pipeline.py
  "$PY" src/evaluation/generate_report_artifacts.py
  "$PY" src/evaluation/generate_architecture_diagrams.py
fi

echo -e "\n\033[1;32mPipeline steps $FROM..$TO finished.\033[0m"
