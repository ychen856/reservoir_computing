#!/usr/bin/env python3
"""Amplitude-only timing pilot using the installed open A/B windowed runner."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
WINDOWS=[4,8,12,16,20,24,28,32,40,48,56,64,72,80,88,96,104,112,120,128,132,136,144,160,192]

def append(path,row):
    with path.open('a') as f:
        f.write(json.dumps(row,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())

def worker(argv):
    # Called only inside a dedicated process, so instrumentation cannot leak between tasks.
    sys.path.insert(0,str(ROOT))
    import src.pass_gqc.windowed as w
    import src.gqc_open_ab_windowed as runner
    meta=json.loads(os.environ['GQC_PILOT_META'])
    events=Path(os.environ['GQC_PILOT_EVENTS'])
    original_rf=w.rf_features;original_fit=w.fit_predict
    def rf(*args,**kwargs):
        start=time.perf_counter();result=original_rf(*args,**kwargs)
        append(events,dict(meta,stage='feature_simulation',seconds=time.perf_counter()-start))
        return result
    def fit(*args,**kwargs):
        start=time.perf_counter();result=original_fit(*args,**kwargs)
        append(events,dict(meta,stage='readout',seconds=time.perf_counter()-start))
        return result
    w.rf_features=rf;w.fit_predict=fit
    sys.argv=[str(ROOT/'src/gqc_open_ab_windowed.py')]+argv
    runner.entry(meta['task'])

def report(output):
    events=output/'timing_events.jsonl'
    if not events.exists():return
    groups={}
    for line in events.read_text().splitlines():
        try:r=json.loads(line)
        except ValueError:continue
        key=(r['design'],r['n_dimers'],r['task'],r['stage'])
        group=groups.setdefault(key,[0,0.]);group[0]+=1;group[1]+=r['seconds']
    rows=[dict(design=d,n_dimers=n,task=t,stage=s,completed_calls=v[0],seconds=v[1],minutes=v[1]/60)
          for (d,n,t,s),v in sorted(groups.items())]
    if rows:
        dest=output/'timing_summary.csv';tmp=dest.with_suffix('.tmp')
        with tmp.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        os.replace(tmp,dest)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--designs',type=int,nargs='+',choices=[5],default=[5])
    p.add_argument('--counts',type=int,nargs='+',default=[1,8,32])
    p.add_argument('--windows',type=int,nargs='+',default=WINDOWS)
    p.add_argument('--tasks',nargs='+',choices=['integral','fourier'],default=['integral','fourier'])
    p.add_argument('--output',type=Path,default=ROOT/'results/pass_gqc/amplitude_timing_pilot')
    p.add_argument('--ep-table',type=Path,default=ROOT/'results/pass_gqc_r2_extended/ep_table.csv')
    p.add_argument('--run',action='store_true')
    a=p.parse_args()
    if any(n not in [1,4,8,16,32] for n in a.counts) or not a.windows or min(a.windows)<2 or max(a.windows)>192:
        p.error('Counts must be 1/4/8/16/32; windows must be within2..192')
    for d in dict.fromkeys(a.designs):
        for n in dict.fromkeys(a.counts):
            print(f'Design{d}, {n} dimers: {", ".join(a.tasks)}, amplitude, seed44, xi2=(0.5,2)',flush=True)
    if not a.run:
        print('Plan only. Add --run to execute.');return
    if not (ROOT/'src/gqc_open_ab_windowed.py').exists():p.error('Install the existing GQC_Open_AB_Windowed scripts first')
    a.output.mkdir(parents=True,exist_ok=True)
    lock=(a.output/'.pilot.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:p.error('Another pilot is using this output')
    events=a.output/'timing_events.jsonl'
    # One output per count avoids subset calls overwriting each other's task summary.
    for d in dict.fromkeys(a.designs):
        for n in dict.fromkeys(a.counts):
            for task in dict.fromkeys(a.tasks):
                dest=a.output/'scale_1'/f'count_{n}'
                args=['--design-indices',str(d),'--counts',str(n),'--seeds','44','--xi2','0.5','2',
                      '--encodings','amplitude','--symbols','3000','--washout','200','--split-gap','192',
                      '--cycles-per-symbol','1','--amplitude','0.0001','--k','8','--points-per-symbol','16',
                      '--windows',*[str(v) for v in a.windows],'--output',str(dest.resolve()),'--ep-table',str(a.ep_table.resolve())]
                env=dict(os.environ,GQC_PILOT_EVENTS=str(events.resolve()),
                         GQC_PILOT_META=json.dumps(dict(design=d,n_dimers=n,task=task)))
                start=time.perf_counter();code=-1
                try:
                    result=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',*args],cwd=ROOT,env=env)
                    code=result.returncode
                finally:
                    append(events,dict(design=d,n_dimers=n,task=task,stage='invocation_wall',seconds=time.perf_counter()-start,returncode=code))
                    report(a.output)
                if code:raise SystemExit(code if code>0 else 1)
    print(f'Timing: {a.output/"timing_summary.csv"}',flush=True)

if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    try:
        if len(sys.argv)>1 and sys.argv[1]=='--worker':worker(sys.argv[2:])
        else:main()
    except KeyboardInterrupt:sys.exit(130)
