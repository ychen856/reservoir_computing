#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo"
exec "${PYTHON_BIN:-python3}" -u src/plot_gqc_design5_benchmark_statistics.py "$@"
