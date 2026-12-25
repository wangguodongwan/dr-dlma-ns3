#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
jobs="${JOBS:-10}"
mkdir -p stages/logs
(cd fig5; bash run.sh --suite ablate --jobs "$jobs" "$@") 2>&1 | tee stages/logs/p0_ablate.log
(cd fig5; bash run.sh --mode improved --variant onehot --jobs "$jobs" "$@") 2>&1 | tee stages/logs/p0_onehot.log
(cd fig5; bash run.sh --mode improved --variant period --capacity 12000 --jobs "$jobs" "$@") 2>&1 | tee stages/logs/p0_gate.log
bash stages/regression.sh "${STAGE:-p0}"