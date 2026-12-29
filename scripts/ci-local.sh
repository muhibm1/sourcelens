#!/usr/bin/env bash
# The gate every change passes: the shared checks, then this project's own (pipeline.json).
#   ./scripts/ci-local.sh          everything
#   ./scripts/ci-local.sh --quick  only the checks that read files, in seconds
set -euo pipefail
cd "$(dirname "$0")/.."
exec node .pipeline/gate.mjs "$@"
