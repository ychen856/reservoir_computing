#!/usr/bin/env bash
# Run with Bash from the reservoir_computing repository root.
set -euo pipefail

stage=${1:-primary}
dimer_selection=${2:-all}
case "$stage" in
  primary|secondary|all) ;;
  *) printf 'Usage: %s [primary|secondary|all] [2|4|all]\n' "$0" >&2; exit 2 ;;
esac
case "$dimer_selection" in
  2|4) dimers_to_run=("$dimer_selection") ;;
  all) dimers_to_run=(2 4) ;;
  *) printf 'Usage: %s [primary|secondary|all] [2|4|all]\n' "$0" >&2; exit 2 ;;
esac

python_bin="${PYTHON_BIN:-python}"
ep_table=results/pass_gqc_r2_extended/ep_table.csv
output_root=results/pass_gqc/inductive_design5_followup
benchmark=(--validation-ratio 0.1 --history-taps 1 10 16)

if [[ ! -f "$ep_table" || ! -f src/run_properties_pass_gqc.py || ! -f src/run_benchmarks_pass_gqc.py ]]; then
  printf 'Run from the passive-gqc repository root with %s available.\n' "$ep_table" >&2
  exit 1
fi
command -v "$python_bin" >/dev/null
"$python_bin" - "$ep_table" <<'PY'
import csv
import math
import sys

with open(sys.argv[1], encoding="utf-8-sig", newline="") as file:
    rows = list(csv.DictReader(file))
if len(rows) <= 5 or not math.isclose(float(rows[5]["r2_ep_ohm"]), 1783.4641327818233, rel_tol=1e-6):
    sys.exit("EP table row 5 does not match the Design 5 used in the open sweep.")
PY

run_job() {
  local module="$1" destination="$2"
  shift 2
  if [[ -f "$destination/.complete" ]]; then
    printf 'Skip completed: %s\n' "$destination"
    return
  fi
  if [[ -e "$destination" ]]; then
    printf 'Move the incomplete output aside before retrying: %s\n' "$destination" >&2
    return 1
  fi
  printf '\nRunning %s -> %s\n' "$module" "$destination"
  "$python_bin" -u -m "$module" "${common[@]}" --xi2 "$xi" --output "$destination" "$@"
  touch "$destination/.complete"
}

for dimers in "${dimers_to_run[@]}"; do
  case "$dimers" in
    2) coupling_nh=2; delays=(1 5); windows=(2 3 10); deterministic=(sine_cube mackey_glass) ;;
    4) coupling_nh=8; delays=(10); windows=(10); deterministic=(sine_cube mackey_glass rossler) ;;
  esac
  common=(
    --ep-table "$ep_table" --design-indices 5 --modes graphene
    --n-dimers "$dimers" --routing interleaved --ordering age
    --coupling-l-nh "$coupling_nh" --coupling-r-ohm 1
    --symbols 3000 --washout 300 --train-ratio 0.8
    --amplitude 0.001 --k 8 --points-per-symbol 16 --ridge 1e-6
  )
  for xi in 0.5 1 2 4 8 12; do
    out="$output_root/${dimers}dimers/xi2_$xi"
    if [[ "$stage" != secondary ]]; then
      run_job src.run_properties_pass_gqc "$out/properties" \
        --seeds 42 43 44 --cycles-per-symbol 0.5 --tasks effective_dimension kernel_rank
      run_job src.run_benchmarks_pass_gqc "$out/deterministic_benchmarks" \
        "${benchmark[@]}" --seeds 42 --cycles-per-symbol 0.5 \
        --horizons 5 10 20 --tasks "${deterministic[@]}"
    fi
    if [[ "$stage" != primary ]]; then
      run_job src.run_benchmarks_pass_gqc "$out/xor_parity" \
        "${benchmark[@]}" --seeds 42 43 44 --cycles-per-symbol 1.0 \
        --delays "${delays[@]}" --windows "${windows[@]}" --tasks xor parity
    fi
  done
done
