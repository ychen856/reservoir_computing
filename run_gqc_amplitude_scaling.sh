#!/usr/bin/env bash
set -euo pipefail

python_bin="${PYTHON_BIN:-python}"
root="${OUTPUT_ROOT:-results/pass_gqc/amplitude_scaling_d5_2nH_xi2_4}"
ep_table="${EP_TABLE:-results/pass_gqc_r2_extended/ep_table.csv}"
windows=(4 8 12 16 20 24 28 32 40 48 56 64 72 80 88 96 104 112 120 128 132 136 144 160 192)
topologies=(open coupled)
case "${TOPOLOGY:-both}" in
  both) ;;
  open|coupled) topologies=("$TOPOLOGY") ;;
  *) printf 'TOPOLOGY must be both, open or coupled.\n' >&2; exit 2 ;;
esac
counts=("$@")
if (( ${#counts[@]} == 0 )); then counts=(32 48 64 16); fi
for count in "${counts[@]}"; do
  case "$count" in 16|32|48|64) ;; *) printf 'Unsupported dimer count: %s\n' "$count" >&2; exit 2 ;; esac
done

if [[ ! -f src/run_pass_gqc_windowed.py || ! -r "$ep_table" ]]; then
  printf 'Run from reservoir_computing with the windowed runner and EP table available.\n' >&2
  exit 1
fi
mkdir -p "$root"
lock="$root/.run_lock"
if ! mkdir "$lock" 2>/dev/null; then
  printf 'Another run may be writing to %s. Check before removing %s.\n' "$root" "$lock" >&2
  exit 1
fi
trap 'rmdir "$lock"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

validate_output() {
  "$python_bin" - "$1" "$2" "$3" "${windows[@]}" <<'PY'
import csv
import math
from pathlib import Path
import sys

root = Path(sys.argv[1])
count = int(sys.argv[2])
topology = sys.argv[3]
expected = {int(value) for value in sys.argv[4:]}
summaries = list(root.rglob("summary.csv"))
if len(summaries) != 1:
    sys.exit(f"Expected one summary.csv under {root}, found {len(summaries)}")
summary = summaries[0]
with summary.open(newline="") as stream:
    rows = list(csv.DictReader(stream))
for task in ("integral_order1", "integral_order2", "fourier"):
    picked = [
        row for row in rows if
        (row["task"], row["source"], row["readout"], row["encoding"])
        == (task, "reservoir", "linear", "amplitude")
    ]
    if len(picked) != len(expected) or {int(row["window"]) for row in picked} != expected:
        sys.exit(f"Missing or duplicated {task} windows in {summary}")
    metric = "test_complex_nrmse" if task == "fourier" else "test_nmse"
    if any(
        int(row["n_dimers"]) != count or row["circuit_type"] != topology
        or int(row["design_index"]) != 5 or float(row["xi2"]) != 4
        or int(row["seed"]) != 44 or row["mode"] != "graphene"
        or not math.isfinite(float(row[metric])) or float(row[metric]) < 0
        or (topology == "coupled" and (
            float(row["coupling_l_nh"]) != 2 or float(row["coupling_r_ohm"]) != 1
        ))
        for row in picked
    ):
        sys.exit(f"Unexpected {task} settings or metric in {summary}")
if any(not (summary.parent / f"fourier_reservoir_L{n}.npz").is_file() for n in expected):
    sys.exit(f"Missing Fourier predictions under {summary.parent}")
PY
}

for count in "${counts[@]}"; do
 for topology in "${topologies[@]}"; do
  output="$root/$topology/${count}dimers"
  if [[ -f "$output/.complete" ]] && validate_output "$output" "$count" "$topology"; then
    printf 'Skip completed: %s\n' "$output"
    continue
  fi
  if [[ -e "$output" ]]; then
    parent="${root}_partial/$topology/${count}dimers"
    mkdir -p "$parent"
    archive=$(mktemp -d "$parent/attempt.XXXXXXXX")
    mv "$output" "$archive/output"
    printf 'Archived previous output: %s\n' "$archive/output"
  fi
  link=()
  if [[ "$topology" == coupled ]]; then link=(--coupling-l-nh 2 --coupling-r-ohm 1); fi
  mkdir -p "$root/$topology"
  start=$(date +%s)
  printf 'Starting %s %s dimers at %s\n' "$topology" "$count" "$(date)"
  "$python_bin" -u -m src.run_pass_gqc_windowed \
    --ep-table "$ep_table" --design-indices 5 --modes graphene --xi2 4 --seeds 44 \
    --counts "$count" --circuit-types "$topology" ${link[@]+"${link[@]}"} \
    --tasks integral fourier --encodings amplitude --readouts linear --windows "${windows[@]}" \
    --symbols 3000 --washout 200 --cycles-per-symbol 1 \
    --routing interleaved --ordering age --output "$output" \
    2>&1 | tee "$root/$topology/${count}dimers.log"
  validate_output "$output" "$count" "$topology"
  elapsed=$(( $(date +%s) - start ))
  printf '%s\n' "$elapsed" > "$output/elapsed_seconds.txt"
  touch "$output/.complete"
  printf 'Finished %s %s dimers in %s seconds\n' "$topology" "$count" "$elapsed"
done
done
