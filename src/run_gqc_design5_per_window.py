#!/usr/bin/env python3
"""Seed44 per-window validation tuning, using the existing amplitude sweep."""
import argparse,csv,fcntl,json,math,os
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
COUNTS=[1,4,8,16,32]
TASKS=['integral_order1','integral_order2','fourier']
WINDOWS=[4,8,12,16,20,24,28,32,40,48,56,64,72,80,88,96,104,112,120,128,132,136,144,160,192]

def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
 if not rows:return
 tmp=p.with_suffix('.tmp');fields=list(dict.fromkeys(k for r in rows for k in r))
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 os.replace(tmp,p)
def candidates(output):
 data=read(output/'all_window_results.csv');groups={}
 for r in data:
  n=int(r['n_dimers']);task=r['task'];w=int(r['window']);s=float(r['scale'])
  if int(r['seed'])!=44 or int(r['design_index'])!=5 or r['encoding']!='amplitude':raise ValueError('Require Design5 amplitude seed44 only')
  if n not in COUNTS or task not in TASKS or w not in WINDOWS:raise ValueError('Unexpected count/task/window')
  val=float(r['validation_complex_nrmse']) if task=='fourier' else math.sqrt(float(r['validation_nmse']))
  test=float(r['test_complex_nrmse']) if task=='fourier' else float(r['test_nrmse'])
  if not all(math.isfinite(v) and v>=0 for v in [val,test]) or not math.isfinite(s) or s<=0:raise ValueError('Invalid score/scale')
  group=groups.setdefault((n,task,w),{})
  if s in group:raise ValueError('Duplicate candidate')
  group[s]=dict(r,validation_nrmse=val,test_nrmse=test)
 if len(groups)!=375:raise ValueError(f'Expected375window groups, found{len(groups)}')
 return groups

def winners(groups):
 result=[]
 for (n,task,w),runs in sorted(groups.items()):
  s=min(runs,key=lambda k:(runs[k]['validation_nrmse'],k));r=runs[s];scales=sorted(runs)
  lo=max((v for v in scales if v<s),default=None);hi=min((v for v in scales if v>s),default=None)
  result.append(dict(n_dimers=n,task=task,window=w,seed=44,scale=s,xi2_A=float(r['xi2_A']),xi2_B=float(r['xi2_B']),
        validation_nrmse=r['validation_nrmse'],test_nrmse=r['test_nrmse'],
        test_worst_bin_nrmse=r.get('test_worst_bin_nrmse','') if task=='fourier' else '',
        lower_scale=lo,upper_scale=hi,status='interior_grid_best' if lo is not None and hi is not None else 'lower_boundary' if lo is None else 'upper_boundary',source=r.get('source','')))
 return result

def plots(rows,folder):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 panels=[('integral_order1','test_nrmse','First-order integral'),('integral_order2','test_nrmse','Second-order integral'),('fourier','test_nrmse','Overall complex NRMSE'),('fourier','test_worst_bin_nrmse','Worst-bin complex NRMSE')]
 for task,col,title in panels:
  fig,ax=plt.subplots(figsize=(6.4,4.6))
  for n in COUNTS:
   a=sorted([r for r in rows if r['n_dimers']==n and r['task']==task],key=lambda r:r['window'])
   if any(r[col]=='' or not math.isfinite(float(r[col])) for r in a):raise ValueError('Missing plot metrics')
   ax.plot([r['window'] for r in a],[float(r[col]) for r in a],'-o',markersize=3,label=f'{n} dimers')
  ax.set_yscale('log');ax.axhline(.1,color='black',ls=':',lw=1.5);ax.set_xlabel('Window (# symbols)');ax.set_ylabel('NRMSE');ax.set_title(title);ax.grid(True,which='both',alpha=.2);ax.legend();fig.tight_layout()
  name=task+('_worst_bin' if col=='test_worst_bin_nrmse' else '')
  fig.savefig(folder/(name+'.png'),dpi=240);fig.savefig(folder/(name+'.pdf'));plt.close(fig)

def export(output,plot=False):
 rows=winners(candidates(output));folder=output/'per_window_paper';folder.mkdir(exist_ok=True)
 write(folder/'selected_points.csv',rows)
 counts={}
 for r in rows:
  key=(r['n_dimers'],r['task'],r['status']);counts[key]=counts.get(key,0)+1
 write(folder/'boundary_audit.csv',[dict(n_dimers=n,task=t,status=s,n_windows=v) for (n,t,s),v in sorted(counts.items())])
 print(f'Exported375 seed44 validation-selected points; {sum(r["status"]!="interior_grid_best" for r in rows)} at boundaries.',flush=True)
 if plot:plots(rows,folder)

def make_plan(a):
 if a.stage=='expand':return [(n,s) for n in a.counts for s in ([.125,128] if n in [1,4,8,16] else [.125,32,64])]
 groups=candidates(a.output);jobs=set()
 for (n,task,w),runs in groups.items():
  if n not in a.counts:continue
  x=min(runs,key=lambda s:(runs[s]['validation_nrmse'],s));values=sorted(runs)
  lo=max((s for s in values if s<x),default=None);hi=min((s for s in values if s>x),default=None)
  if lo is None:jobs.add((n,x/2))
  elif math.log(x/lo)>a.log_step:jobs.add((n,float(f'{math.sqrt(lo*x):.6g}')))
  if hi is None:jobs.add((n,x*2))
  elif math.log(hi/x)>a.log_step:jobs.add((n,float(f'{math.sqrt(x*hi):.6g}')))
 # Only propose new conditions. Each condition evaluates all windows and both task families.
 known={(n,s) for (n,t,w),runs in groups.items() for s in runs}
 return sorted(jobs-known)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--stage',choices=['expand','refine','report'],default='expand')
 p.add_argument('--counts',type=int,nargs='+',choices=COUNTS,default=COUNTS)
 p.add_argument('--round',type=int,default=1,help='Named frozen refinement batch; increase for the next adaptive round')
 p.add_argument('--log-step',type=float,default=.17,help='Refine a neighbor interval only when log ratio exceeds this')
 p.add_argument('--output',type=Path,default=ROOT/'results/pass_gqc/design5_amplitude_sweep')
 p.add_argument('--pilot',type=Path,default=ROOT/'results/pass_gqc/amplitude_timing_pilot')
 p.add_argument('--ep-table',type=Path,default=ROOT/'results/pass_gqc_r2_extended/ep_table.csv')
 p.add_argument('--plot',action='store_true');p.add_argument('--run',action='store_true');a=p.parse_args()
 if a.round<1 or not math.isfinite(a.log_step) or a.log_step<=0:p.error('Invalid round/log-step')
 if not (a.output/'sweep_index.json').exists():p.error('Original sweep output and sweep_index.json required')
 if a.stage=='report':export(a.output,a.plot);return
 folder=a.output/'per_window_plans';name=f'{a.stage}_round{a.round}_counts'+ '-'.join(map(str,sorted(set(a.counts))))+'.json';path=folder/name
 cfg=dict(stage=a.stage,counts=sorted(set(a.counts)),round=a.round,log_step=a.log_step)
 if path.exists():
  saved=json.loads(path.read_text())
  if saved['config']!=cfg:p.error('Plan options changed; use another --round')
  plan=[tuple(j) for j in saved['jobs']]
 else:plan=make_plan(a)
 for n,s in plan:print(f'{n} dimers, s={s:.12g}, xi_A={s/2:.12g}, xi_B={s*2:.12g}: integral + fourier',flush=True)
 costs={1:1.10,4:3.68,8:7.13,16:12.20,32:22.34}
 print(f'{len(plan)} conditions; baseline estimate {sum(costs[n] for n,s in plan)/60:.2f}h before cache reuse.',flush=True)
 if not a.run:print('Plan only. Add --run. Refinement plans can be large: inspect first.');return
 controller=ROOT/'src/run_gqc_design5_amplitude_sweep.py'
 if not controller.exists():p.error('Original coarse sweep controller required')
 lock=(a.output/'.per_window.lock').open('a')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:p.error('Another per-window launcher is active')
 folder.mkdir(exist_ok=True)
 if not path.exists():
  tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(dict(config=cfg,jobs=plan),indent=2)+'\n');os.replace(tmp,path)
 for n,s in plan:
  subprocess.run([sys.executable,'-u',str(controller),'--counts',str(n),'--scales',repr(s),'--tasks','integral','fourier','--output',str(a.output.resolve()),'--pilot',str(a.pilot.resolve()),'--ep-table',str(a.ep_table.resolve()),'--run'],cwd=ROOT,check=True)
 export(a.output,a.plot)

if __name__=='__main__':
 try:main()
 except KeyboardInterrupt:sys.exit(130)
 except subprocess.CalledProcessError as e:sys.exit(e.returncode if e.returncode>0 else 1)
