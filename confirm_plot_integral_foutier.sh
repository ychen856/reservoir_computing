#!/usr/bin/env bash

python3 - <<'PY'
from pathlib import Path
from src.run_gqc_design5_per_window_confirm import read, report

output = Path("results/pass_gqc/paper_results/design5_per_window_confirm")
records = {}

for row in read(output / "selected_seed_results.csv"):
    for key in ["n_dimers", "window", "seed"]:
        row[key] = int(row[key])

    for key in [
        "scale", "xi2_A", "xi2_B",
        "validation_nrmse", "test_nrmse"
    ]:
        row[key] = float(row[key])

    value = row.get("test_worst_bin_nrmse")
    row["test_worst_bin_nrmse"] = float(value) if value else None

    key = (row["n_dimers"], row["task"], row["window"], row["seed"])
    records[key] = row

report(output, records, plot=True)
print(f"圖表已更新：{output}")
PY