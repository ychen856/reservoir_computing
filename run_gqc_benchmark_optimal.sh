#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
exec "${PYTHON_BIN:-python3}" -u src/find_gqc_benchmark_optimal.py \
 --output "${OUTPUT_ROOT:-results/pass_gqc/design5_optimal_search}" \
 --ep-table "${EP_TABLE:-results/pass_gqc_r2_extended/ep_table.csv}" "$@"
