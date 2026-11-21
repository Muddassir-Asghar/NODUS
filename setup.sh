#!/usr/bin/env bash
# ==============================================================================
# Nodus - Architecture-Aware Multi-Agent System for Repository-Level Refactoring
# Setup Script (setup.sh) - Linux / WSL Environment
#
# Tasks:
#   1. Validates system dependencies (Python 3, Java JDK 17+, Git, Curl).
#   2. Initializes and configures the Python virtual environment (venv/).
#   3. Installs requirements with CUDA / CPU PyTorch Geometric support.
#   4. Autonomously downloads, installs, and configures the Joern CLI.
#   5. Configures memory limits suitable for RTX 5060 laptop (8GB VRAM limit).
# ==============================================================================

set -eo pipefail

# ANSI Color Codes
GREEN="\033[0;32m"
BLUE="\033[0;34m"
YELLOW="\033[1;33m"
RED="\033[0;31m"
NC="\033[0m"

log_info() {
    echo -e "${BLUE}[INFO]${NC} $(date '+%Y-%m-%d %H:%M:%S') $1"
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
VENV_DIR="${PROJECT_ROOT}/venv"
JOERN_DIR="${HOME}/bin/joern"

log_info "Starting Nodus Phase 1 Environment Setup in: ${PROJECT_ROOT}"

# ------------------------------------------------------------------------------
# 1. System Prerequisite Checks
# ------------------------------------------------------------------------------
log_info "Verifying core system utilities (curl, git, python3)..."
for cmd in curl git python3; do
    if ! command -v "$cmd" &> /dev/null; then
        log_error "Missing required command: '${cmd}'. Please install it and re-run."
        exit 1
    fi
done

# Joern requires a modern Java Runtime (JDK 17 or higher)
log_info "Checking Java Runtime Environment for Joern..."
if command -v java &> /dev/null; then
    JAVA_VER=$(java -version 2>&1 | awk -F '"' '/version/ {print $2}' | awk -F '.' '{print $1}')
    # In Java >= 9, major version is the first token
    if [ "${JAVA_VER}" -lt 17 ] 2>/dev/null; then
        log_warn "Detected Java version ${JAVA_VER}. Joern CLI performs best with Java 17 or higher."
    else
        log_success "Java Runtime validated (major version: ${JAVA_VER})."
    fi
else
    log_warn "Java not found. Joern requires OpenJDK 17+."
    if command -v apt-get &> /dev/null && [ "$(id -u)" -eq 0 ]; then
        log_info "Attempting to install openjdk-17-jre-headless via apt..."
        apt-get update && apt-get install -y openjdk-17-jre-headless
    elif command -v sudo &> /dev/null; then
        log_warn "If Joern fails to launch, please install OpenJDK: 'sudo apt-get install -y openjdk-17-jdk'"
    fi
fi

# ------------------------------------------------------------------------------
# 2. Virtual Environment Initialization
# ------------------------------------------------------------------------------
if [ ! -d "${VENV_DIR}" ]; then
    log_info "Creating Python virtual environment in '${VENV_DIR}'..."
    python3 -m venv "${VENV_DIR}"
    log_success "Virtual environment created."
else
    log_info "Existing virtual environment found in '${VENV_DIR}'."
fi

# Activate virtual environment
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
log_info "Activated virtual environment: $(which python)"

# Upgrade package installers
log_info "Upgrading pip, setuptools, and wheel..."
pip install --upgrade pip setuptools wheel --quiet

# ------------------------------------------------------------------------------
# 3. Dependency Installation
# ------------------------------------------------------------------------------
if [ -f "${PROJECT_ROOT}/requirements.txt" ]; then
    log_info "Installing Python dependencies from requirements.txt..."
    pip install -r "${PROJECT_ROOT}/requirements.txt"
    log_success "Python dependencies installed successfully."
else
    log_error "requirements.txt not found in ${PROJECT_ROOT}."
    exit 1
fi

# ------------------------------------------------------------------------------
# 4. Joern CLI Autonomous Installation
# ------------------------------------------------------------------------------
log_info "Checking for Joern CLI binaries..."

JOERN_FOUND=false
if command -v joern-parse &> /dev/null && command -v joern-export &> /dev/null; then
    JOERN_FOUND=true
    log_success "Joern CLI found in system PATH: $(command -v joern-parse)"
elif [ -x "${JOERN_DIR}/joern-parse" ] && [ -x "${JOERN_DIR}/joern-export" ]; then
    JOERN_FOUND=true
    export PATH="${JOERN_DIR}:${PATH}"
    log_success "Joern CLI found in: ${JOERN_DIR}"
fi

if [ "$JOERN_FOUND" = false ]; then
    log_info "Joern not found. Initiating autonomous download and install..."
    INSTALLER_SCRIPT="/tmp/joern-install.sh"
    
    JOERN_VERSION="${JOERN_VERSION:-v4.0.653}"   # version the project was verified with
    log_info "Downloading joern-install.sh (${JOERN_VERSION}) from GitHub..."
    curl -fsSL "https://github.com/joernio/joern/releases/download/${JOERN_VERSION}/joern-install.sh" -o "${INSTALLER_SCRIPT}"
    chmod +x "${INSTALLER_SCRIPT}"

    mkdir -p "${JOERN_DIR}"
    log_info "Executing Joern installer into ${JOERN_DIR}..."
    
    # Run the installer pointing to JOERN_DIR
    if "${INSTALLER_SCRIPT}" --install-dir="${JOERN_DIR}" --version="${JOERN_VERSION}" --interactive=false 2>&1; then
        log_success "Joern installed successfully into ${JOERN_DIR}."
    elif "${INSTALLER_SCRIPT}" --install-dir="${JOERN_DIR}" 2>&1; then
        log_success "Joern installed successfully."
    else
        log_warn "Direct installer script execution had warnings. Checking bin presence..."
    fi
    
    rm -f "${INSTALLER_SCRIPT}"

    # Verify if binaries exist in install directory or sub-bin
    if [ -x "${JOERN_DIR}/joern-parse" ]; then
        export PATH="${JOERN_DIR}:${PATH}"
    elif [ -x "${JOERN_DIR}/bin/joern-parse" ]; then
        export PATH="${JOERN_DIR}/bin:${PATH}"
    elif [ -x "${HOME}/bin/joern/joern-cli/joern-parse" ]; then
        export PATH="${HOME}/bin/joern/joern-cli:${PATH}"
    fi
fi

# ------------------------------------------------------------------------------
# 5. Persist PATH and Configure Memory Safeguards
# ------------------------------------------------------------------------------
log_info "Configuring environment hooks and memory safeguards..."

# Set JVM Heap limit for Joern so it does not crowd out system memory / GPU RAM
# Given RTX 5060 8GB laptop, capping Joern JVM heap to 4GB avoids host RAM starvation
JAVA_OPTS_LINE='export JAVA_OPTS="-Xmx4G -Xms1G -XX:+UseG1GC"'
JOERN_PATH_LINE="export PATH=\"${JOERN_DIR}:${JOERN_DIR}/bin:\${PATH}\""

# Append to venv activate script so it takes effect on every session
ACTIVATE_SCRIPT="${VENV_DIR}/bin/activate"
if ! grep -q "JAVA_OPTS" "${ACTIVATE_SCRIPT}"; then
    echo "" >> "${ACTIVATE_SCRIPT}"
    echo "# Nodus Environment Configurations" >> "${ACTIVATE_SCRIPT}"
    echo "${JAVA_OPTS_LINE}" >> "${ACTIVATE_SCRIPT}"
    echo "${JOERN_PATH_LINE}" >> "${ACTIVATE_SCRIPT}"
    log_info "Appended JAVA_OPTS and Joern PATH to ${ACTIVATE_SCRIPT}."
fi

# Also ensure ~/.bashrc has Joern PATH if not present
if [ -f "${HOME}/.bashrc" ] && ! grep -q "bin/joern" "${HOME}/.bashrc"; then
    echo "" >> "${HOME}/.bashrc"
    echo "# Joern CLI path for Nodus" >> "${HOME}/.bashrc"
    echo "${JOERN_PATH_LINE}" >> "${HOME}/.bashrc"
fi

eval "${JAVA_OPTS_LINE}"

# ------------------------------------------------------------------------------
# 6. Verification
# ------------------------------------------------------------------------------
log_info "Verifying Python environment..."
python3 -c "
import torch
import torch_geometric
import networkx as nx
import pandas as pd
import sklearn
print(f'PyTorch: {torch.__version__} (CUDA available: {torch.cuda.is_available()})')
if torch.cuda.is_available():
    print(f'CUDA Device: {torch.cuda.get_device_name(0)}')
print(f'PyG: {torch_geometric.__version__}')
print(f'NetworkX: {nx.__version__}')
print(f'Pandas: {pd.__version__}')
"

log_success "================================================================="
log_success " Nodus Phase 1 environment successfully initialized!"
log_success " To activate your environment in this shell:"
log_success "   source venv/bin/activate"
log_success "================================================================="
