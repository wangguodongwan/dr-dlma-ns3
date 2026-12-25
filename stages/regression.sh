#!/usr/bin/env bash
# Usage: bash stages/regression.sh p0|p1|p2|quick
set -euo pipefail
cd "$(dirname "$0")/.."
stage="${1:-quick}"
mkdir -p stages/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python="${DR_PYTHON:-$HOME/dqn-venv/bin/python}"
{
    date -u
    "$python" -B stages/guards.py
    bash run.sh test
    "$python" -Bu report.py
    cd fig5
    bash run.sh --check
    bash run.sh report
    LD_LIBRARY_PATH="${NS338_ROOT:-$HOME/dqn-338}/build/lib:${LD_LIBRARY_PATH:-}" "$python" -Bu oracle.py
    if [[ "$stage" != quick ]]; then bash run.sh report --stages; "$python" -B ../stages/snapshot.py "$stage"; fi
    echo "Passed: $stage"
} 2>&1 | tee "stages/logs/${stage}_regression.log"