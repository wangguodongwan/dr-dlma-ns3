#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
while [[ $# -gt 0 ]]; do
    case "$1" in
      --jobs) export JOBS="$2"; shift 2 ;;
      --force) force=--force; shift ;;
      *) echo "Usage: bash reproduce.sh [--jobs N] [--force]. For one configuration use bash run.sh." >&2; exit 2 ;;
    esac
done
STAGE=p1 bash stages/p0.sh ${force:-}