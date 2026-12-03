#!/usr/bin/env bash
# Add only Design5 amplitude Fourier, counts1/4, scale128 to the existing sweep.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo"
python_bin="${PYTHON_BIN:-python3}"
output_root="${OUTPUT_ROOT:-results/pass_gqc/design5_amplitude_sweep}"
pilot_root="${PILOT_ROOT:-results/pass_gqc/amplitude_timing_pilot}"
ep_table="${EP_TABLE:-results/pass_gqc_r2_extended/ep_table.csv}"
if [[ ! -f src/run_gqc_design5_amplitude_sweep.py ]]; then
  echo 'Missing src/run_gqc_design5_amplitude_sweep.py; keep the existing coarse runner installed.' >&2
  exit 1
fi
if [[ ! -f "$output_root/sweep_config.json" || ! -f "$output_root/sweep_index.json" ]]; then
  echo 'Original sweep output required. Set OUTPUT_ROOT to the completed coarse/refined sweep directory.' >&2
  exit 1
fi
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
exec "$python_bin" -u src/run_gqc_design5_amplitude_sweep.py \
 --output "$output_root" --pilot "$pilot_root" --ep-table "$ep_table" \
 --counts 1 4 --scales 128 --tasks fourier "$@"
