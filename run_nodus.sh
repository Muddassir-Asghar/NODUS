#!/usr/bin/env bash
# Wrapper redirecting to run_nodus
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/run_nodus" "$@"
