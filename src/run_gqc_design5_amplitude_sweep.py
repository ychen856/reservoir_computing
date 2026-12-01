#!/usr/bin/env python3
"""Design5 amplitude scale sweep; reuse the completed scale1 timing pilot."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
WINDOWS=[4,8,12,16,20,24,28,32,40,48,56,64,72,80,88,96,104,112,120,128,132,136,144,160,192]

def read(p):
    if not p.exists():return []
    with p.open(newline='') as f:return list(csv.DictReader(f))

def write(p,rows):
    if not rows:return
    tmp=p.with_suffix('.tmp');fields=list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(tmp,p)

def append(p,row):
    with p.open('a') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())

def directory(a,s,n):
    return (a.pilot if s==1 else a.output)/f'scale_{s:g}'/f'count_{n}'

def harvest(a):
    rows=[];curves=[];best=[]
    # Persistent index preserves previous requested counts/scales across subset runs.
    index=json.loads((a.output/'sweep_index.json').read_text())
    for item in index:
        s,n,task=item['scale'],item['n_dimers'],item['task']
        p=Path(item['directory'])/'design_5'/task/'summary.csv'
        data=read(p)
        for name in (['integral_order1','integral_order2'] if task=='integral' else ['fourier']):
            selected=[r for r in data if r['task']==name]
            if not selected:continue
            if any(int(r['design_index'])!=5 or int(r['n_dimers'])!=n or int(r['seed'])!=44 or r['encoding']!='amplitude'
                   or not math.isclose(float(r['xi2_A']),.5*s,rel_tol=1e-12)
                   or not math.isclose(float(r['xi2_B']),2*s,rel_tol=1e-12) for r in selected):
                raise ValueError(f'Unexpected condition: {p}')
            if len({int(r['window']) for r in selected})!=len(selected):raise ValueError(f'Duplicate windows: {p}')
            col='validation_nmse' if task=='integral' else 'validation_complex_nrmse'
            tests='test_nrmse' if task=='integral' else 'test_complex_nrmse'
            for r in selected:
                val=float(r[col]);err=float(r[tests])
                if not math.isfinite(val) or val<0 or not math.isfinite(err):raise ValueError(f'Invalid scores: {p}')
                rows.append(dict(r,scale=s,source=str(p)))
                curves.append(dict(n_dimers=n,task=name,scale=s,window=int(r['window']),
                                   validation_nrmse=math.sqrt(val) if task=='integral' else val,
                                   test_nrmse=err,xi2_A=.5*s,xi2_B=2*s))
    write(a.output/'all_window_results.csv',rows)
    summaries=[]
    for n in sorted({r['n_dimers'] for r in curves}):
        for task in sorted({r['task'] for r in curves if r['n_dimers']==n}):
            for s in sorted({r['scale'] for r in curves if r['n_dimers']==n and r['task']==task}):
                points=[r for r in curves if r['n_dimers']==n and r['task']==task and r['scale']==s]
                # Never compare incomplete curves or curves with different windows.
                if {r['window'] for r in points}!=set(WINDOWS):continue
                summaries.append(dict(n_dimers=n,task=task,scale=s,xi2_A=.5*s,xi2_B=2*s,
                    validation_mean_nrmse=sum(r['validation_nrmse'] for r in points)/len(points),
                    validation_worst_nrmse=max(r['validation_nrmse'] for r in points),
                    test_mean_nrmse=sum(r['test_nrmse'] for r in points)/len(points),n_windows=len(points)))
    write(a.output/'curve_scores.csv',summaries)
    for n,task in sorted({(r['n_dimers'],r['task']) for r in summaries}):
        candidates=[r for r in summaries if r['n_dimers']==n and r['task']==task]
        winner=min(candidates,key=lambda r:(r['validation_mean_nrmse'],r['scale']))
        scales=sorted({r['scale'] for r in candidates});x=winner['scale']
        best.append(dict(winner,bracketed=min(scales)<x<max(scales),
                         status='interior_grid_best' if min(scales)<x<max(scales) else 'boundary_grid_best'))
    write(a.output/'optimal_curve_points.csv',best)
    per_window=[]
    for n,task,w in sorted({(r['n_dimers'],r['task'],r['window']) for r in curves}):
        candidates=[r for r in curves if (r['n_dimers'],r['task'],r['window'])==(n,task,w)]
        per_window.append(min(candidates,key=lambda r:(r['validation_nrmse'],r['scale'])))
    write(a.output/'optimal_per_window.csv',per_window)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scales',type=float,nargs='+',default=[.25,.5,1,2,4,8,16])
    p.add_argument('--counts',type=int,nargs='+',choices=[1,4,8,16,32],default=[1,4,8,16,32])
    p.add_argument('--tasks',nargs='+',choices=['integral','fourier'],default=['integral','fourier'])
    p.add_argument('--pilot',type=Path,default=ROOT/'results/pass_gqc/amplitude_timing_pilot')
    p.add_argument('--output',type=Path,default=ROOT/'results/pass_gqc/design5_amplitude_sweep')
    p.add_argument('--ep-table',type=Path,default=ROOT/'results/pass_gqc_r2_extended/ep_table.csv')
    p.add_argument('--run',action='store_true')
    a=p.parse_args()
    if any(not math.isfinite(s) or s<=0 for s in a.scales):p.error('Scales must be finite and positive')
    scales=sorted(set(a.scales));counts=sorted(set(a.counts));tasks=list(dict.fromkeys(a.tasks))
    # Legacy runner uses :g in paths. Reject scales whose output names would collide.
    if len({f'{s:g}' for s in scales})!=len(scales):p.error('Scale directory names collide')
    for s in scales:print(f's={s:g}: xi_A={.5*s:g}, xi_B={2*s:g}; counts={counts}; tasks={tasks}',flush=True)
    if not a.run:print('Plan only. Add --run. Scale1 uses the original pilot directory.');return
    worker=ROOT/'src/run_gqc_amplitude_pilot.py';common=ROOT/'src/gqc_open_ab_windowed.py'
    if not worker.exists() or not common.exists():p.error('Keep the working Design5 amplitude pilot scripts installed')
    if not a.ep_table.exists():p.error('EP table not found')
    a.output.mkdir(parents=True,exist_ok=True);a.pilot.mkdir(parents=True,exist_ok=True)
    locks=[]
    for path in sorted({a.output/'.sweep.lock',a.pilot/'.pilot.lock'}):
        lock=path.open('a')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:p.error(f'Another process uses {path.parent}')
        locks.append(lock)
    cfg=dict(protocol='Design5 amplitude; seed44; all25windows; shared features; xi=(.5s,2s)',
             pilot=str(a.pilot.resolve()),ep_table=str(a.ep_table.resolve()),
             ep_sha256=hashlib.sha256(a.ep_table.read_bytes()).hexdigest(),
             controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest(),
             common_sha256=hashlib.sha256(common.read_bytes()).hexdigest())
    conf=a.output/'sweep_config.json'
    if conf.exists() and json.loads(conf.read_text())!=cfg:p.error('Configuration/source changed. Use a new output and matching pilot checkpoint source.')
    conf.write_text(json.dumps(cfg,indent=2)+'\n')
    idx=a.output/'sweep_index.json';index=json.loads(idx.read_text()) if idx.exists() else []
    known={(r['scale'],r['n_dimers'],r['task']) for r in index}
    for s in scales:
        for n in counts:
            for task in tasks:
                if (s,n,task) not in known:index.append(dict(scale=s,n_dimers=n,task=task,directory=str(directory(a,s,n).resolve())))
    tmp=idx.with_suffix('.tmp');tmp.write_text(json.dumps(index,indent=2)+'\n');os.replace(tmp,idx)
    events=a.output/'timing_events.jsonl'
    for s in scales:
        for n in counts:
            for task in tasks:
                dest=directory(a,s,n)
                args=['--design-indices','5','--counts',str(n),'--seeds','44','--xi2',str(.5*s),str(2*s),
                      '--encodings','amplitude','--symbols','3000','--washout','200','--split-gap','192',
                      '--cycles-per-symbol','1','--amplitude','0.0001','--k','8','--points-per-symbol','16',
                      '--windows',*[str(v) for v in WINDOWS],'--output',str(dest.resolve()),'--ep-table',str(a.ep_table.resolve())]
                meta=dict(design=5,n_dimers=n,task=task,scale=s)
                env=dict(os.environ,GQC_PILOT_EVENTS=str(events.resolve()),GQC_PILOT_META=json.dumps(meta))
                start=time.perf_counter();code=-1
                try:
                    code=subprocess.run([sys.executable,'-u',str(worker),'--worker',*args],cwd=ROOT,env=env).returncode
                finally:
                    append(events,dict(meta,stage='invocation_wall',seconds=time.perf_counter()-start,returncode=code))
                    harvest(a)
                if code:raise SystemExit(code if code>0 else 1)
    print(f'Complete: {a.output/"optimal_curve_points.csv"}',flush=True)

if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    try:main()
    except KeyboardInterrupt:sys.exit(130)
