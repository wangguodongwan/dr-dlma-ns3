#!/usr/bin/env bash
# Reuse only version-matched learner runs. The short reservation studies are regenerated.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../logs
{
  bash run.sh dynamic.py
  bash run.sh report.py
  bash run.sh static.py 8
  bash run.sh static_report.py 8
  bash run.sh static.py 6
  bash run.sh static_report.py 6
  bash run.sh homogeneous.py
  bash run.sh compare7.py
  bash run.sh distributed.py
  bash ../regression.sh p2
} 2>&1 | tee "../logs/all-p2-$(date +%Y%m%d_%H%M%S).log"