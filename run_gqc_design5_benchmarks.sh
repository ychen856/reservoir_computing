#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo"
python_bin="${PYTHON_BIN:-python3}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
exec "$python_bin" -u src/run_gqc_design5_benchmarks.py \
  --ep-table "${EP_TABLE:-results/pass_gqc_r2_extended/ep_table.csv}" \
  --output "${OUTPUT_ROOT:-results/pass_gqc/design5_open_benchmarks_addon2}" "$@"
