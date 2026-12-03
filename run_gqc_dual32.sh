#!/usr/bin/env bash
set -euo pipefail

python_bin="${PYTHON_BIN:-python}"
ep_table="${EP_TABLE:-results/pass_gqc_r2_extended/ep_table.csv}"
default_root=results/pass_gqc/amplitude_dual32_d5_xi2_0p5_2
pilot_flags=()
ab_only=0
if [[ "${1:-}" == --ab-only ]]; then
  pilot_flags=(--ab-only)
  ab_only=1
  default_root="${default_root}_ab_only"
  shift
fi
root="${DUAL_ROOT:-$default_root}"
windows=(4 8 12 16 20 24 28 32 40 48 56 64 72 80 88 96 104 112 120 128 132 136 144 160 192)
topologies=(open coupled)
case "${1:-both}" in
  both) ;;
  open|coupled) topologies=("$1") ;;
  *) printf 'Usage: %s [--ab-only] [open|coupled|both]\n' "$0" >&2; exit 2 ;;
esac
pilot="$(cd "$(dirname "$0")" && pwd)/run_pass_gqc_dual_pilot.py"
if [[ ! -f src/run_pass_gqc_windowed.py || ! -r "$ep_table" || ! -r "$pilot" ]]; then
  printf 'Run from reservoir_computing with the runner, EP table and bundled pilot.\n' >&2
  exit 1
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$root"
lock="$root/.run_lock"
mkdir "$lock" || { printf 'Check lock %s before continuing.\n' "$lock" >&2; exit 1; }
trap 'rmdir "$lock"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for topology in "${topologies[@]}"; do
  output="$root/$topology"
  if [[ -f "$output/.complete" && -s "$output/summary.csv" ]]; then
    printf 'Skip completed: %s\n' "$output"
    continue
  fi
  if [[ -e "$output" ]]; then
    parent="${root}_partial/$topology"
    mkdir -p "$parent"
    archive=$(mktemp -d "$parent/attempt.XXXXXXXX")
    mv "$output" "$archive/output"
  fi
  link=()
  if [[ "$topology" == coupled ]]; then link=(--coupling-l-nh 2 --coupling-r-ohm 1); fi
  start=$(date +%s)
  # The pilot takes the number of dimers per bank. A16 + B16 totals 32.
  "$python_bin" -u "$pilot" \
    --ep-table "$ep_table" --design-indices 5 --modes graphene --xi2 0.5 2 --seeds 44 \
    --n-dimers 16 --tasks windowed --encodings amplitude --windows "${windows[@]}" \
    --symbols 3000 --washout 200 --cycles-per-symbol 1 --amplitude 0.0001 \
    --k 8 --points-per-symbol 16 --routing interleaved --ordering age \
    ${pilot_flags[@]+"${pilot_flags[@]}"} ${link[@]+"${link[@]}"} --output "$output" 2>&1 | tee "$root/$topology.log"
  "$python_bin" - "$output" "$ab_only" "${windows[@]}" <<'PY'
import csv
import itertools
import math
from pathlib import Path
import sys

root = Path(sys.argv[1])
ab_only = sys.argv[2] == "1"
windows = [int(v) for v in sys.argv[3:]]
variants = ("dual_AB",) if ab_only else ("dual_AB", "matched_AA", "matched_BB", "homogeneous_A")
tasks = ("integral_order1", "integral_order2", "fourier")
expected = set(itertools.product(variants, tasks, windows))
with (root / "summary.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
observed = {(r["configuration"], r["task"], int(r["window"])) for r in rows}
if observed != expected or len(rows) != len(expected) or any(
    r["encoding"] != "amplitude" or int(r["features"]) != 512
    or not all(math.isfinite(float(r[m])) for m in ("validation", "test")) for r in rows
):
    sys.exit(f"Missing or invalid dual pilot rows in {root}")
for variant, window in itertools.product(variants, windows):
    for name in (f"{variant}_fourier_{window}.npz", f"{variant}_amplitude_integral_{window}.npz"):
        if not (root / name).is_file():
            sys.exit(f"Missing predictions: {root / name}")
PY
  elapsed=$(( $(date +%s) - start ))
  printf '%s\n' "$elapsed" > "$output/elapsed_seconds.txt"
  touch "$output/.complete"
  printf 'Finished dual 32 %s in %s seconds\n' "$topology" "$elapsed"
done
