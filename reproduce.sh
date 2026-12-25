#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p stages/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python="${DR_PYTHON:-$HOME/dqn-venv/bin/python}"
{
    bash run.sh test
    if [[ "${1:-}" == --github ]]; then
        shift
        "$python" -Bu original.py
        bash run.sh --mode github --slots 50000
    fi
    bash sweep.sh "$@"
    "$python" -Bu report.py --sweep
} 2>&1 | tee "stages/logs/root_$(date +%Y%m%d_%H%M%S).log"