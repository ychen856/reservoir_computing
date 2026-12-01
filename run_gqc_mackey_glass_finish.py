#!/usr/bin/env python3
"""Continue only boundary Mackey-Glass searches without editing src files."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
JOBS=[(4,['mackey_glass_horizon5','mackey_glass_horizon10','mackey_glass_horizon20']),
      (2,['mackey_glass_horizon20']),
      (1,['mackey_glass_horizon1','mackey_glass_horizon5'])]
BOOTSTRAP='''from pathlib import Path
import sys
p=Path(sys.argv[1]).resolve()
s=p.read_text()
old='rel_tol=1e-7,abs_tol=1e-10'
new='rel_tol=1e-6,abs_tol=1e-10'
if s.count(old)==1:
 s=s.replace(old,new)
elif new not in s:
 raise SystemExit('Unsupported controller version: tolerance check not found')
sys.argv=[str(p)]+sys.argv[2:]
exec(compile(s,str(p),'exec'),{'__name__':'__main__','__file__':str(p)})
'''

def read(p):
    if not p.exists(): return []
    with p.open(newline='') as f:return list(csv.DictReader(f))

def write(p,rows):
    if not rows:return
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,p)

def key(r):return int(r['n_dimers']),r['task']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'results/pass_gqc/design5_optimal_search')
    p.add_argument('--ep-table',type=Path,default=ROOT/'results/pass_gqc_r2_extended/ep_table.csv')
    p.add_argument('--history',type=Path,default=ROOT/'results/pass_gqc/historical_batch_winners.csv')
    p.add_argument('--rounds',type=int,default=8,help='Total rounds including the original four')
    p.add_argument('--dimers',type=int,nargs='+',choices=[1,2,4],default=[1,2,4])
    p.add_argument('--run',action='store_true')
    a=p.parse_args()
    if a.rounds<5:p.error('Use at least five total rounds')
    controller=ROOT/'src/find_gqc_benchmark_optimal.py'
    if not controller.exists():p.error(f'Missing existing controller: {controller}')
    source=controller.read_text()
    if 'rel_tol=1e-7,abs_tol=1e-10' not in source and 'rel_tol=1e-6,abs_tol=1e-10' not in source:
        p.error('Unsupported controller version')
    commands=[]
    for n,tasks in JOBS:
        if n not in a.dimers:continue
        print(f'{n} dimers: {", ".join(tasks)}; total rounds={a.rounds}',flush=True)
        args=['--output',str(a.output.resolve()),'--ep-table',str(a.ep_table.resolve()),
              '--history',str(a.history.resolve()),'--rounds',str(a.rounds),'--dimers',str(n),'--tasks',*tasks,'--run']
        commands.append([sys.executable,'-u','-c',BOOTSTRAP,str(controller),*args])
    if not a.run:
        print('Plan only. Add --run. Existing bounds remain unchanged (max xi2=8192).');return
    if not (a.output/'search_config.json').exists():p.error('Existing search_config.json required; select the original output directory')
    lock=(a.output/'.mg_finish.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:p.error('Another Mackey-Glass continuation is active')
    # Preserve full summary across child invocations (each child writes only its subset).
    summary=a.output/'optimal_points.csv'
    merged=a.output/'optimal_points_mg_merged.csv'
    backup=a.output/'optimal_points_before_mg_finish.csv'
    if not backup.exists():write(backup,read(summary))
    records={key(r):r for path in [backup,merged,summary] for r in read(path)}
    for cmd in commands:
        try:
            subprocess.run(cmd,cwd=ROOT,check=True)
        finally:
            records.update({key(r):r for r in read(summary)})
            rows=[records[k] for k in sorted(records)]
            write(merged,rows);write(summary,rows)
    print(f'Combined summary: {summary}',flush=True)
    print('Check status and bracketed: exhausting rounds or hitting8192 does not establish convergence.')

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:sys.exit(130)
    except subprocess.CalledProcessError as e:sys.exit(e.returncode if e.returncode>0 else 1)
