#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
exec "${PYTHON_BIN:-python3}" -u src/run_gqc_design5_amplitude_confirm.py \
 --output "${OUTPUT_ROOT:-results/pass_gqc/design5_amplitude_confirm}" \
 --baseline "${BASELINE_CSV:-results/pass_gqc/design5_amplitude_sweep/all_window_results.csv}" \
 --ep-table "${EP_TABLE:-results/pass_gqc_r2_extended/ep_table.csv}" "$@"
