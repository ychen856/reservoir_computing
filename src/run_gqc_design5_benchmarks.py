#!/usr/bin/env python3
"""Run the full Design 5 open benchmark grid with feature/result checkpoints."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_write(path, obj):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    os.replace(temporary, path)


def npz_write(path, **arrays):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def csv_write(path, rows):
    import csv
    temporary = path.with_suffix('.csv.tmp')
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def completed(directory, marker_name):
    marker = directory / marker_name
    try:
        info = json.loads(marker.read_text())
        if all(sha(directory / name) == value for name, value in info['files'].items()):
            return info
    except (OSError, ValueError, KeyError):
        pass
    return None


def main():
    from src.pass_gqc.common import parser, validate, load_cases, simulate
    from src.tasks.benchmarks.suite import TASKS, tasks, evaluate
    from src.task_evaluation import history_features

    p = parser('benchmarks', TASKS)
    p.set_defaults(design_indices=[5], modes=['graphene'], seeds=[42, 43, 44],
                   xi2=[.5, 1, 2, 4, 8, 12], 
                   routing='interleaved', ordering='age',
                   symbols=3000, washout=300, train_ratio=.8, cycles_per_symbol=.5,
                   amplitude=.001, k=8, points_per_symbol=16, ridge=1e-6,
                   output=Path('results/pass_gqc/design5_open_benchmarks'))
    p.add_argument('--dimers', type=int, nargs='+', default=[1, 2, 4])
    p.add_argument('--validation-ratio', type=float, default=.1)
    p.add_argument('--windows', type=int, nargs='+', default=[2, 3, 5, 10])
    p.add_argument('--delays', type=int, nargs='+', default=[1, 2, 5, 10])
    p.add_argument('--horizons', type=int, nargs='+', default=[1, 5, 10, 20])
    p.add_argument('--history-taps', type=int, nargs='+', default=[1, 10, 16])
    p.add_argument('--plan', action='store_true')
    a = p.parse_args()
    validate(a)
    if (a.design_indices != [5] or a.modes != ['graphene'] or a.routing != 'interleaved'
            or a.ordering != 'age' or getattr(a, 'coupling_l_nh', None) is not None):
        p.error('This runner requires Design 5 graphene, open, interleaved, age ordering')
    if (not np.isfinite(a.validation_ratio) or not 0 < a.validation_ratio < 1-a.train_ratio
            or min(a.dimers) < 1 or min(a.seeds) < 0 or min(a.windows) < 2
            or min(a.delays+a.horizons+a.history_taps) < 1
            or max(a.history_taps)-1 > a.washout):
        p.error('Invalid split, dimer count, delay, horizon or history taps')
    a.ep_table = a.ep_table.resolve()
    a.output = a.output.resolve()
    source_paths = sorted(ROOT.joinpath('src').rglob('*.py'))
    source_hash = {str(path.relative_to(ROOT)): sha(path) for path in source_paths
                   if '__pycache__' not in path.parts}
    # The full source snapshot prevents silent reuse across changed simulation/evaluation code.
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()
              if k not in ('plan', 'n_dimers', 'tasks', 'dimers', 'seeds', 'xi2', 'output')}
    config.update(ep_table_sha256=sha(a.ep_table), source_sha256=source_hash,
                  protocol='ZOH; chronological train/validation/test; Mackey-Glass horizon purge')
    jobs = []
    for count in dict.fromkeys(a.dimers):
        a.n_dimers = count
        validate(a)
        jobs.extend(load_cases(a))
    print(f'Design 5 open: {len(jobs)} circuit/seed settings; tasks={a.tasks}', flush=True)
    if a.plan:
        for case in jobs:
            for family in a.tasks:
                names = [name for name, _ in tasks(family, a, case.seed)]
                print(f'{case.n_dimers} dimers xi2={case.xi2:g} seed={case.seed}: {", ".join(names)}')
        return
    a.output.mkdir(parents=True, exist_ok=True)
    records = []
    with (a.output / '.runner.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another benchmark process is using this output directory')
        for case in jobs:
            a.n_dimers = case.n_dimers
            case_dir = a.output / f'{case.n_dimers}dimers' / f'xi2_{case.xi2:g}' / f'seed_{case.seed}'
            case_dir.mkdir(parents=True, exist_ok=True)
            case_config = dict(config, n_dimers=case.n_dimers, xi2=case.xi2, seed=case.seed)
            meta = case_dir / 'config.json'
            if meta.exists() and json.loads(meta.read_text()) != case_config:
                raise ValueError(f'Configuration/source changed at {case_dir}. Choose another --output.')
            json_write(meta, case_config)
            feature_dir = case_dir / 'features'
            feature_dir.mkdir(exist_ok=True)
            for family in dict.fromkeys(a.tasks):
                for name, task in tasks(family, a, case.seed):
                    directory = case_dir / name
                    directory.mkdir(exist_ok=True)
                    checkpoint = completed(directory, 'complete.json')
                    if checkpoint:
                        print(f'Skip completed: {case.n_dimers}dimers xi2={case.xi2:g} seed={case.seed} {name}', flush=True)
                        records.extend(checkpoint['rows'])
                        continue
                    print(f'Run: {case.n_dimers}dimers xi2={case.xi2:g} seed={case.seed} {name}', flush=True)
                    u = np.ascontiguousarray(task.u)
                    signal_id = hashlib.sha256(u.dtype.str.encode() + str(u.shape).encode() + u.tobytes()).hexdigest()
                    feature_path = feature_dir / (signal_id + '.npz')
                    feature_marker = signal_id + '.json'
                    if completed(feature_dir, feature_marker):
                        with np.load(feature_path, allow_pickle=False) as saved:
                            X = saved['X']
                    else:
                        X = simulate(case, task.u, a).X
                        if X.ndim != 2 or len(X) != len(task.u) or not np.isfinite(X).all():
                            raise ValueError('Invalid reservoir features')
                        npz_write(feature_path, X=X, u=task.u)
                        json_write(feature_dir / feature_marker, dict(files={feature_path.name: sha(feature_path)}))
                    gap = task.target_offset if family == 'mackey_glass' else 0
                    valid = np.arange(task.washout, len(task.u))
                    train_end = int(len(valid) * task.train_ratio)
                    val_end = train_end + int(len(valid) * a.validation_ratio)
                    train, validation, test = valid[:train_end], valid[train_end+gap:val_end], valid[val_end+gap:]
                    if min(len(train), len(validation), len(test)) < 3:
                        raise ValueError(f'Too few samples after purge for {name}')
                    rows, files = [], {str(Path("..") / "features" / feature_path.name): sha(feature_path)}
                    methods = [('reservoir', X)]
                    methods.extend((f'input_history{taps}', history_features(task.u, taps))
                                   for taps in dict.fromkeys(a.history_taps))
                    for method, features in methods:
                        val_metrics, val_arrays = evaluate(features, task, a, gap, split=(train, validation))
                        test_metrics, test_arrays = evaluate(features, task, a, gap, split=(train, test))
                        if not np.isfinite([val_metrics['test'], test_metrics['test']]).all():
                            raise ValueError(f'Nonfinite score in {name}/{method}')
                        for split, arrays in [('validation', val_arrays), ('test', test_arrays)]:
                            path = directory / f'{method}_{split}.npz'
                            npz_write(path, **arrays)
                            files[path.name] = sha(path)
                        rows.append(dict(design_index=5, topology='open', mode='graphene',
                                         n_dimers=case.n_dimers, xi2=case.xi2, seed=case.seed,
                                         r2_ohm=case.r2_ohm, r2_ep_ohm=case.r2_ep_ohm,
                                         family=family, task=name, method=method,
                                         metric=test_metrics['metric'], train=test_metrics['train'],
                                         validation=val_metrics['test'], test=test_metrics['test'],
                                         n_train=len(train), n_validation=len(validation), n_test=len(test),
                                         purge_symbols=gap, feature_dim=features.shape[1],
                                         feature_file=str(feature_path), prediction_file=str(directory / f'{method}_test.npz')))
                    # Include target and original symbol indices for later plotting/retraining.
                    target_path = directory / 'targets.npz'
                    npz_write(target_path, y=task.y, train_indices=train, validation_indices=validation, test_indices=test)
                    files[target_path.name] = sha(target_path)
                    json_write(directory / 'complete.json', dict(files=files, rows=rows))
                    records.extend(rows)
                    csv_write(a.output / 'all_results.csv', records)
        csv_write(a.output / 'all_results.csv', records)
        groups = {}
        for row in records:
            groups.setdefault((row['n_dimers'], row['task'], row['method']), []).append(row)
        selected, summary = [], []
        for (count, task_name, method), rows in groups.items():
            points = {xi: [r for r in rows if r['xi2'] == xi] for xi in dict.fromkeys(a.xi2)}
            seeds = set(a.seeds)
            if any(len(runs) != len(seeds) or {r['seed'] for r in runs} != seeds for runs in points.values()):
                raise ValueError(f'Incomplete grid: {count}/{task_name}/{method}')
            sign = 1 if rows[0]['metric'] == 'accuracy' else -1
            best = max(sorted(points), key=lambda xi: sign*np.mean([r['validation'] for r in points[xi]]))
            chosen = points[best]
            selected.extend(dict(row, selected_xi2=best) for row in chosen)
            scores = [r['test'] for r in chosen]
            summary.append(dict(n_dimers=count, task=task_name, method=method, metric=rows[0]['metric'],
                                selected_xi2=best, validation_mean=float(np.mean([r['validation'] for r in chosen])),
                                test_mean=float(np.mean(scores)), test_std=float(np.std(scores, ddof=1)) if len(scores)>1 else 0.,
                                n_seeds=len(scores)))
        csv_write(a.output / 'selected_results.csv', selected)
        csv_write(a.output / 'summary.csv', summary)
        print(f'Complete. {len(records)} result rows. Output: {a.output}', flush=True)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        main()
    except KeyboardInterrupt:
        print('Interrupted. Completed task and feature checkpoints are retained.', file=sys.stderr)
        sys.exit(130)
