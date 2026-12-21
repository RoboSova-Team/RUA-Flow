#!/usr/bin/env bash
# Launch an interactive RoboDojo episode: bash scripts/run_robodojo.sh [TASK] [SEED] [GPU]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "${ROOT}/integrations/robodojo/run.sh" "$@"
