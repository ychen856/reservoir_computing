#!/usr/bin/env python3
"""Audit the three open four-dimer benchmark candidates for the report."""
import argparse
import csv
import math
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path("results/pass_gqc")
EP_TABLE = Path("results/pass_gqc_r2_extended/ep_table.csv")
OUTPUT = ROOT / "benchmark_report_followup"
TASKS = ("mackey_glass_horizon5", "mackey_glass_horizon10", "rossler")
TARGET = ("open", 4, 37, 12.0)
# These are the comparators with published held-out scores in the interim report.
REFERENCES = {
    TASKS[0]: ("open", 4, 5, 12.0),
    TASKS[1]: ("open", 4, 5, 8.0),
    TASKS[2]: ("coupled", 4, 5, 12.0),
}
ROOTS = (
    (ROOT / "single_sweep/benchmarks", "open"),
    (ROOT / "server/2dimers", "open"),
    (ROOT / "parallel4_sweep/benchmarks", "open"),
    (ROOT / "parallel4v2_sweep/benchmarks", "open"),
    (ROOT / "inductive_full_grid", "coupled"),
    (ROOT / "inductive_design5_followup", "coupled"),
    (OUTPUT, "open"),
)


def number(value):
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None


def read_metrics(path, topology, validation, tests):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            task = row.get("task")
            if task not in TASKS or row.get("mode") != "graphene":
                continue
            if row.get("method") != "reservoir" or row.get("metric") != "nrmse":
                continue
            if row.get("status", "ok") != "ok" or number(row.get("seed")) != 42:
                continue
            if number(row.get("n_train")) != 2160:
                continue
            dimers = number(row.get("n_dimers"))
            design = number(row.get("design_index"))
            xi2 = number(row.get("xi2"))
            if dimers not in (1, 2, 4) or design not in (5, 37) or xi2 is None:
                continue
            if dimers > 1 and (row.get("routing"), row.get("ordering")) != ("interleaved", "age"):
                continue
            key = (topology, int(dimers), int(design), xi2)
            gap = {TASKS[0]: 5, TASKS[1]: 10, TASKS[2]: 0}[task]
            # Validate the original split, including the Mackey–Glass purge.
            for column, count, destination in (
                ("validation", "n_validation", validation), ("test", "n_test", tests)
            ):
                score = number(row.get(column))
                if score is not None and number(row.get(count)) == 270 - gap:
                    destination.setdefault(task, {}).setdefault(key, []).append((score, path))


def unique_score(entries):
    if not entries:
        return None
    score = entries[0][0]
    if all(math.isclose(score, value, rel_tol=1e-8, abs_tol=1e-12) for value, _ in entries):
        return score
    return None


def audit(roots):
    validation, tests = {}, {}
    for root, topology in roots:
        for name in ("summary.csv", "selected_test.csv"):
            for path in sorted(root.rglob(name)):
                read_metrics(path, topology, validation, tests)
    return validation, tests


def plan(validation, tests):
    pending = []
    for task in TASKS:
        val = validation.get(task, {})
        test = tests.get(task, {})
        existing = unique_score(test.get(TARGET))
        if existing is not None:
            print(f"{task}: existing target test NRMSE = {existing:.8g} ({test[TARGET][0][1]})")
            continue
        if test.get(TARGET):
            print(f"{task}: conflicting target test files. Inspect before rerunning.")
            continue
        candidate = unique_score(val.get(TARGET))
        reference = unique_score(val.get(REFERENCES[task]))
        if candidate is None or reference is None:
            print(f"{task}: review needed. Target validation={candidate}, reference validation={reference}.")
            continue
        # Compare all uniquely identified, already evaluated settings on validation.
        contenders = [unique_score(entries) for key, entries in val.items()
                      if key != TARGET and unique_score(test.get(key)) is not None]
        incumbent = min([reference, *(score for score in contenders if score is not None)])
        if candidate < incumbent and not math.isclose(candidate, incumbent, rel_tol=1e-8):
            print(f"{task}: run. Target validation {candidate:.8g}, comparator {incumbent:.8g}.")
            pending.append(task)
        else:
            print(f"{task}: skip. Target validation {candidate:.8g}, comparator {incumbent:.8g}.")
    return pending


def run(family, tasks, execute):
    args = [
        sys.executable, "-u", "-m", "src.run_benchmarks_pass_gqc",
        "--ep-table", str(EP_TABLE), "--tasks", family,
        "--design-indices", "37", "--modes", "graphene", "--xi2", "12",
        "--seeds", "42", "--n-dimers", "4", "--routing", "interleaved", "--ordering", "age",
        "--symbols", "3000", "--washout", "300", "--train-ratio", "0.8",
        "--validation-ratio", "0.1", "--cycles-per-symbol", "0.5",
        "--amplitude", "0.001", "--k", "8", "--points-per-symbol", "16",
        "--ridge", "1e-6", "--history-taps", "1", "10", "16",
    ]
    if family == "mackey_glass":
        args += ["--horizons", *(task.removeprefix("mackey_glass_horizon") for task in tasks)]
    if not execute:
        print(shlex.join([*args, "--output", str(OUTPUT / family / "<new-attempt>" / "results")]))
        return
    parent = OUTPUT / family
    parent.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix="attempt.", dir=parent)) / "results"
    print(shlex.join([*args, "--output", str(attempt)]), flush=True)
    subprocess.run([*args, "--output", str(attempt)], check=True)
    _, tests = audit(((attempt, "open"),))
    for task in tasks:
        score = unique_score(tests.get(task, {}).get(TARGET))
        if score is None:
            raise SystemExit(f"No valid held-out result for {task} in {attempt}")
        print(f"{task}: held-out test NRMSE {score:.8g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run candidates that pass the audit")
    parser.add_argument("--coupled-results", action="append", type=Path, default=[],
                        help="Additional verified coupled benchmark directory (repeatable)")
    args = parser.parse_args()
    if not Path("src/run_benchmarks_pass_gqc.py").is_file():
        parser.error("Run from the reservoir_computing repository root.")
    if args.run and not EP_TABLE.is_file():
        parser.error(f"Missing {EP_TABLE}")
    for root in args.coupled_results:
        if not root.is_dir():
            parser.error(f"Missing coupled benchmark directory: {root}")
    if not any(root.is_dir() for root, _ in ROOTS[:4]):
        parser.error("No original benchmark result directories found.")
    roots = (*ROOTS, *((root, "coupled") for root in args.coupled_results))
    pending = plan(*audit(roots))
    for family in ("mackey_glass", "rossler"):
        tasks = [task for task in pending if task.startswith(family)]
        if tasks:
            run(family, tasks, args.run)


if __name__ == "__main__":
    main()
