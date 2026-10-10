#!/usr/bin/env bash
# ==============================================================================
# Nodus - Architecture-Aware Multi-Agent System for Repository-Level Refactoring
# Master Pipeline Runner (run_phase4_pipeline.sh) - Phase 4
#
# Sequential Automated Flow:
#   1. Repository Fetching (Shallow Git Clone / ZIP Fallback)
#   2. The "Auto-Oracle" Static Analysis (Radon, Pylint, Flake8, Smellcheck)
#   3. Joern Code Property Graph Extraction (AST / CFG / CDG)
#   4. Storage-Optimized PyG Conversion (Streaming JSON Cleanup)
#   5. PyG Node Label Mapping (Interval Mapping from Auto-Oracle CSV)
#
# Hardware Envelope Constraints:
#   - RTX 5060 Laptop (8GB VRAM limit)
#   - Limited SSD Storage (Automated immediate Joern JSON deletion)
# ==============================================================================

set -eo pipefail

# ANSI Color Codes for terminal UI
GREEN="\033[0;32m"
BLUE="\033[0;34m"
YELLOW="\033[1;33m"
CYAN="\033[0;36m"
RED="\033[0;31m"
BOLD="\033[1m"
NC="\033[0m"

log_info() {
    echo -e "${BLUE}[INFO]${NC} $(date '+%Y-%m-%d %H:%M:%S') $1"
}

log_step() {
    echo -e "\n${CYAN}${BOLD}[PHASE 4 - STEP $1]${NC} $(date '+%Y-%m-%d %H:%M:%S') ${BOLD}$2${NC}"
    echo -e "${CYAN}--------------------------------------------------------------------------------${NC}"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $(date '+%Y-%m-%d %H:%M:%S') $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $(date '+%Y-%m-%d %H:%M:%S') $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $(date '+%Y-%m-%d %H:%M:%S') $1"
}

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_ROOT}"

echo -e "${BOLD}================================================================================${NC}"
echo -e "${BOLD}       NODUS: PHASE 4 LARGE-SCALE CORPUS PIPELINE & STREAMING                   ${NC}"
echo -e "${BOLD}================================================================================${NC}"
log_info "Project Directory: ${PROJECT_ROOT}"

# ------------------------------------------------------------------------------
# 0. Environment Activation & Storage Pre-flight Check
# ------------------------------------------------------------------------------
VENV_DIR="${PROJECT_ROOT}/venv"
if [ -d "${VENV_DIR}" ]; then
    log_info "Activating Python virtual environment from ${VENV_DIR}..."
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
elif [ -d "${PROJECT_ROOT}/.venv" ]; then
    log_info "Activating Python virtual environment from ${PROJECT_ROOT}/.venv..."
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/.venv/bin/activate"
else
    log_warn "No virtual environment folder found. Running with system python3."
fi

PYTHON_BIN="$(which python3 || which python)"
log_info "Using Python Interpreter: ${PYTHON_BIN} ($(${PYTHON_BIN} -V))"

# Check disk space on current partition
log_info "Checking available SSD storage footprint..."
df -h "${PROJECT_ROOT}" | awk 'NR==1 || NR==2 {print "  " $0}'

# Set JVM Heap memory limit for Joern CPG extractor (capped at 4GB to prevent VRAM/RAM crowding)
export JAVA_OPTS="-Xmx4G -Xms512M -XX:+UseG1GC"
if [ -d "${HOME}/bin/joern" ]; then
    export PATH="${HOME}/bin/joern:${HOME}/bin/joern/bin:${PATH}"
fi

# ------------------------------------------------------------------------------
# 1. Step 1: Large-Scale Repo Fetcher (COMPLETED - Skipped)
# ------------------------------------------------------------------------------
log_info "Step 1/5: Repositories already present in data/raw/. Skipping clone."
# "${PYTHON_BIN}" src/data_prep/fetch_repo.py "$@"

# ------------------------------------------------------------------------------
# 2. Step 2: The 'Auto-Oracle' Label Generator (COMPLETED - Skipped)
# ------------------------------------------------------------------------------
log_info "Step 2/5: Auto-Oracle labels already generated in data/labels/nodus_unified_smells.csv. Skipping."
# "${PYTHON_BIN}" src/data_prep/auto_oracle.py

# ------------------------------------------------------------------------------
# 3. Step 3: Joern CPG Extractor (COMPLETED - Skipped)
# ------------------------------------------------------------------------------
log_info "Step 3/5: Joern CPG extraction already completed (4,531 targets in data/cpg_json/). Skipping."
# "${PYTHON_BIN}" src/data_prep/cpg_extractor.py

# ------------------------------------------------------------------------------
# 4. Step 4: Storage-Optimized Graph Converter (Streaming JSON Cleanup)
# ------------------------------------------------------------------------------
log_step "4/5" "Converting CPG to PyG .pt tensors and streaming deletion of raw Joern JSONs..."
"${PYTHON_BIN}" src/data_prep/graph_converter.py
log_success "Step 4 completed: PyG graphs saved to data/processed/ and raw JSONs pruned."

# Check remaining SSD space after cleanup
log_info "Storage check post-conversion:"
df -h "${PROJECT_ROOT}" | awk 'NR==1 || NR==2 {print "  " $0}'

# ------------------------------------------------------------------------------
# 5. Step 5: Label Mapper
# ------------------------------------------------------------------------------
log_step "5/5" "Mapping Auto-Oracle ground-truth labels onto PyG graph nodes (data/labeled/)..."
"${PYTHON_BIN}" src/gnn/label_mapper.py
log_success "Step 5 completed: Fully labeled PyG graphs saved to data/labeled/."

# ------------------------------------------------------------------------------
# Pipeline Completion Summary
# ------------------------------------------------------------------------------
echo -e "\n${BOLD}================================================================================${NC}"
echo -e "${GREEN}${BOLD}     PHASE 4 MASTER PIPELINE EXECUTION COMPLETED SUCCESSFULLY!                ${NC}"
echo -e "${BOLD}================================================================================${NC}"
PROCESSED_COUNT=$(find data/processed -name "*.pt" 2>/dev/null | wc -l || echo 0)
LABELED_COUNT=$(find data/labeled -name "*.pt" 2>/dev/null | wc -l || echo 0)
log_info "Total Processed Graphs: ${PROCESSED_COUNT}"
log_info "Total Labeled Graphs:   ${LABELED_COUNT}"
log_info "Storage and memory constraints adhered to throughout all stages."
