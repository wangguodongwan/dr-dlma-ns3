#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash run.sh --mode improved --variant onehot --sweep "$@"