#!/usr/bin/env python3
"""Bounded adaptive xi2 search; historical validation winners seed the search."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))

def atomic(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)

def target_args(task):
    for prefix, family, flag in [('parity_window','parity','--windows'), ('xor_delay','xor','--delays'), ('mackey_glass_horizon','mackey_glass','--horizons')]:
        if task.startswith(prefix):
            return ['--tasks', family, flag, str(int(task[len(prefix):]))]
    return ['--tasks', task]

def score(row):
    value = float(row['validation_mean'])
    if not math.isfinite(value):
        raise ValueError('Nonfinite validation score')
    return -value if row['metric'] == 'accuracy' else value

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--history', type=Path, default=ROOT/'results/pass_gqc/historical_batch_winners.csv')
    p.add_argument('--output', type=Path, default=ROOT/'results/pass_gqc/design5_optimal_search')
    p.add_argument('--ep-table', type=Path, default=ROOT/'results/pass_gqc_r2_extended/ep_table.csv')
    p.add_argument('--dimers', type=int, nargs='+', default=[1,2,4])
    p.add_argument('--tasks', nargs='+', help='Exact task names, e.g. henon rossler parity_window3')
    p.add_argument('--rounds', type=int, default=4)
    p.add_argument('--min-xi', type=float, default=.03125)
    p.add_argument('--max-xi', type=float, default=8192)
    p.add_argument('--log-width', type=float, default=.08, help='Stop when bracket upper/lower <= exp(value)')
    p.add_argument('--run', action='store_true', help='Without this flag, print initial plans only')
    a = p.parse_args()
    if not (0<a.min_xi<a.max_xi and a.rounds>=1 and a.log_width>0):
        p.error('Invalid search limits')
    history = [r for r in read(a.history) if r['method']=='reservoir' and int(r['n_seeds'])==3]
    groups = {}
    for r in history:
        key=(int(r['n_dimers']),r['task'])
        if key[0] in a.dimers and (not a.tasks or key[1] in a.tasks):
            groups.setdefault(key,[]).append(r)
    if not groups:
        p.error('No matching historical groups')
    if a.tasks and set(a.tasks)-{k[1] for k in groups}:
        p.error('Unknown task names')
    if a.run:
        a.output.mkdir(parents=True,exist_ok=True)
        search_lock=(a.output/'.search.lock').open('a')
        try: fcntl.flock(search_lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: p.error('Another search is using this output directory')
        # Freeze controller settings and history; child runner verifies circuit/source config.
        cfg=dict(history_sha256=hashlib.sha256(a.history.read_bytes()).hexdigest(),
                 ep_table=str(a.ep_table.resolve()),min_xi=a.min_xi,max_xi=a.max_xi,
                 log_width=a.log_width,seeds=[42,43,44])
        marker=a.output/'search_config.json'
        if marker.exists() and json.loads(marker.read_text())!=cfg:
            p.error('Search configuration changed; choose another --output')
        marker.write_text(json.dumps(cfg,indent=2)+'\n')
    results=[]
    for (n,task), prior in sorted(groups.items()):
        rows=list(prior)
        status='round_limit'
        for iteration in range(a.rounds):
            # Historical summaries are sparse winner points, not full sweep data.
            best=min(rows,key=score); x=float(best['selected_xi2'])
            values=sorted({float(r['selected_xi2']) for r in rows})
            lower=max((v for v in values if v<x), default=None)
            upper=min((v for v in values if v>x), default=None)
            lo=lower if lower is not None else max(a.min_xi,x/2)
            hi=upper if upper is not None else min(a.max_xi,x*2)
            if lower is not None and upper is not None and math.log(hi/lo)<=a.log_width:
                status='bracket_width_reached';break
            candidates={x}
            if lo<x: candidates.add(math.sqrt(lo*x) if lower is not None else lo)
            if hi>x: candidates.add(math.sqrt(x*hi) if upper is not None else hi)
            candidates=sorted({float(f'{v:.6g}') for v in candidates if a.min_xi<=v<=a.max_xi})
            fresh=[v for v in candidates if v not in values]
            if not fresh:
                status='search_limit_or_precision';break
            # Include incumbent: new round keeps a directly comparable reference point.
            grid=sorted(set(fresh+[x]))
            dest=a.output/f'{n}dimers'/task/f'round_{iteration+1:02d}'
            cmd=[sys.executable,'-u',str(ROOT/'src/run_gqc_design5_benchmarks.py'),
                 '--ep-table',str(a.ep_table.resolve()),'--output',str(dest.resolve()),
                 '--dimers',str(n),'--seeds','42','43','44','--xi2',*[str(v) for v in grid],*target_args(task)]
            print(f'{n} dimers / {task} / round {iteration+1}: xi2={grid}',flush=True)
            if not a.run: break
            # Reinvoke after interruption: child validates and reuses task/feature checkpoints.
            subprocess.run(cmd,cwd=ROOT,check=True)
            raw=[r for r in read(dest/'all_results.csv') if r['method']=='reservoir' and r['task']==task]
            for v in grid:
                runs=[r for r in raw if float(r['xi2'])==v]
                if len(runs)!=3 or {int(r['seed']) for r in runs}!={42,43,44}:
                    raise ValueError(f'Incomplete seed grid: {dest}/{v}')
                tests=[float(r['test']) for r in runs]
                mean=sum(tests)/3
                row=dict(n_dimers=n,task=task,method='reservoir',metric=runs[0]['metric'],selected_xi2=v,
                         validation_mean=sum(float(r['validation']) for r in runs)/3,
                         test_mean=mean,test_std=math.sqrt(sum((t-mean)**2 for t in tests)/2),n_seeds=3,
                         source=str(dest))
                score(row)
                if v==x and not math.isclose(float(row['validation_mean']),float(best['validation_mean']),rel_tol=1e-7,abs_tol=1e-10):
                    raise ValueError('Recomputed incumbent differs from history. Check source, EP table and protocol; use matching history before continuing.')
                rows.append(row)
            atomic(a.output/f'points_{n}dimers_{task}.csv',[
                {k:r.get(k,'history') for k in ['n_dimers','task','method','metric','selected_xi2','validation_mean','test_mean','test_std','n_seeds','source']} for r in rows])
        if a.run:
            best=min(rows,key=score)
            x=float(best['selected_xi2']); vals=sorted({float(r['selected_xi2']) for r in rows})
            bracketed=any(v<x for v in vals) and any(v>x for v in vals)
            results.append({**{k:best[k] for k in ['n_dimers','task','selected_xi2','metric','validation_mean','test_mean','test_std','n_seeds']},
                            'status':status,'bracketed':bracketed,'source':best.get('source',best.get('batch','history'))})
            atomic(a.output/'optimal_points.csv',results)
    if not a.run: print('Plan only. Add --run to execute. Historical experiment protocol must match the runner.')
    else: print(f'Results: {a.output / "optimal_points.csv"}')

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: sys.exit(130)
    except subprocess.CalledProcessError as e: sys.exit(e.returncode if e.returncode>0 else 1)
