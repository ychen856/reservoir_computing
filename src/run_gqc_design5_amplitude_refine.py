#!/usr/bin/env python3
"""Targeted geometric fine sweep plus upper-range extension, Design5 amplitude."""
import argparse
import fcntl
import math
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def jobs(phase,counts):
    candidates=[
      ('fine_main','fine',[4,8,16,32],[math.sqrt(2),2*math.sqrt(2)]),
      ('fine_4_lower','fine',[4],[1/math.sqrt(2)]),
      ('fine_1','fine',[1],[4*math.sqrt(2),8*math.sqrt(2)]),
      ('extend_fourier','extend',[1,4,8,16],[32.,64.])]
    result=[]
    for label,kind,ns,scales in candidates:
        selected=[n for n in ns if n in counts]
        if selected and (phase=='all' or phase==kind):result.append((label,selected,scales))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['all','fine','extend'],default='all')
    p.add_argument('--counts',type=int,nargs='+',choices=[1,4,8,16,32],default=[1,4,8,16,32])
    p.add_argument('--output',type=Path,default=ROOT/'results/pass_gqc/design5_amplitude_sweep')
    p.add_argument('--pilot',type=Path,default=ROOT/'results/pass_gqc/amplitude_timing_pilot')
    p.add_argument('--ep-table',type=Path,default=ROOT/'results/pass_gqc_r2_extended/ep_table.csv')
    p.add_argument('--run',action='store_true')
    a=p.parse_args();plan=jobs(a.phase,a.counts)
    for label,ns,scales in plan:
        print(f'{label}: counts={ns}; scales={[float(f"{s:.12g}") for s in scales]}; integral + fourier',flush=True)
    print(f'{sum(len(ns)*len(ss) for _,ns,ss in plan)} new scale/count conditions (before cache hits).',flush=True)
    if not a.run:print('Plan only. Add --run.');return
    controller=ROOT/'src/run_gqc_design5_amplitude_sweep.py'
    if not controller.exists():p.error('Existing amplitude sweep controller required')
    if not (a.output/'sweep_config.json').exists() or not (a.output/'sweep_index.json').exists():
        p.error('Select the original completed coarse sweep output; configuration and index required')
    lock=(a.output/'.refine.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:p.error('Another refinement launcher is active')
    for label,ns,scales in plan:
        print(f'Running {label}',flush=True)
        cmd=[sys.executable,'-u',str(controller),'--counts',*[str(n) for n in ns],
             '--scales',*[repr(s) for s in scales],'--tasks','integral','fourier',
             '--output',str(a.output.resolve()),'--pilot',str(a.pilot.resolve()),
             '--ep-table',str(a.ep_table.resolve()),'--run']
        subprocess.run(cmd,cwd=ROOT,check=True)
    print(f'Updated combined results: {a.output}',flush=True)

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:sys.exit(130)
    except subprocess.CalledProcessError as e:sys.exit(e.returncode if e.returncode>0 else 1)
