#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
exec "${PYTHON_BIN:-python3}" -u src/fit_gqc_qam_awgn_isi_readout.py \
 --features "${FEATURE_ROOT:-results/pass_gqc/qam256_d5_awgn_isi}" \
 --output "${READOUT_ROOT:-results/pass_gqc/qam256_d5_awgn_isi_readout}" "$@"
