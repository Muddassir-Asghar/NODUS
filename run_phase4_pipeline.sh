#!/usr/bin/env bash
# Deprecated name kept for existing notes/commands: forwards to run_pipeline.sh.
# The Phase-4 version skipped fetch/oracle/extraction and ran only conversion + labelling.
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_pipeline.sh" "$@"
