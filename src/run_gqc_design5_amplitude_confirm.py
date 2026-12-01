#!/usr/bin/env python3
"""Fixed-candidate amplitude confirmation with seeds42/43 and existing seed44."""
import argparse,csv,fcntl,hashlib,json,math,os
from pathlib import Path
import subprocess,sys
from statistics import mean,stdev
ROOT=Path(__file__).resolve().parents[1]
WINDOWS=[4,8,12,16,20,24,28,32,40,48,56,64,72,80,88,96,104,112,120,128,132,136,144,160,192]

def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
 if not rows:return
 tmp=p.with_suffix('.tmp');fields=list(dict.fromkeys(k for r in rows for k in r))
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 os.replace(tmp,p)
def selected(rows,n,task,s,seed):
 return [r for r in rows if int(r['n_dimers'])==n and r['task']==task and int(r['seed'])==seed and math.isclose(float(r['xi2_A']),.5*s,rel_tol=1e-12) and math.isclose(float(r['xi2_B']),2*s,rel_tol=1e-12)]
def checked(rows,n,task,s,seed):
 a=selected(rows,n,task,s,seed)
 if len(a)!=25 or {int(r['window']) for r in a}!=set(WINDOWS):raise ValueError(f'Missing/duplicate windows: {n}/{task}/s{s}/seed{seed}')
 out=[]
 for r in a:
  if int(r['design_index'])!=5 or r['encoding']!='amplitude':raise ValueError('Unexpected design/encoding')
  v= float(r['validation_complex_nrmse']) if task=='fourier' else math.sqrt(float(r['validation_nmse']))
  t= float(r['test_complex_nrmse']) if task=='fourier' else float(r['test_nrmse'])
  if not all(math.isfinite(x) and x>=0 for x in [v,t]):raise ValueError('Invalid scores')
  out.append(dict(n_dimers=n,task=task,scale=s,xi2_A=.5*s,xi2_B=2*s,seed=seed,window=int(r['window']),validation_nrmse=v,test_nrmse=t))
 return out

def report(output,records):
 write(output/'selected_seed_results.csv',records)
 groups={}
 for r in records:groups.setdefault((r['n_dimers'],r['task'],r['window']),[]).append(r)
 stats=[]
 for (n,t,w),a in sorted(groups.items()):
  if {r['seed'] for r in a}!={42,43,44}:continue
  stats.append(dict(n_dimers=n,task=t,scale=a[0]['scale'],xi2_A=a[0]['xi2_A'],xi2_B=a[0]['xi2_B'],window=w,n_seeds=3,
                    validation_mean_nrmse=mean(r['validation_nrmse'] for r in a),validation_std=stdev(r['validation_nrmse'] for r in a),
                    test_mean_nrmse=mean(r['test_nrmse'] for r in a),test_std=stdev(r['test_nrmse'] for r in a)))
 write(output/'confirmed_window_stats.csv',stats)
 curves=[]
 for n,t in sorted({(r['n_dimers'],r['task']) for r in records}):
  a=[r for r in records if (r['n_dimers'],r['task'])==(n,t)]
  seeds={seed:[r for r in a if r['seed']==seed] for seed in [42,43,44]}
  if any(len(v)!=25 for v in seeds.values()):continue
  vs=[mean(r['validation_nrmse'] for r in seeds[k]) for k in seeds];ts=[mean(r['test_nrmse'] for r in seeds[k]) for k in seeds]
  curves.append(dict(n_dimers=n,task=t,scale=a[0]['scale'],n_seeds=3,n_windows=25,validation_curve_mean=mean(vs),validation_curve_std=stdev(vs),test_curve_mean=mean(ts),test_curve_std=stdev(ts)))
 write(output/'confirmed_curve_stats.csv',curves)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--points',type=Path,default=ROOT/'amplitude_selected_points.csv')
 p.add_argument('--baseline',type=Path,default=ROOT/'results/pass_gqc/design5_amplitude_sweep/all_window_results.csv')
 p.add_argument('--output',type=Path,default=ROOT/'results/pass_gqc/design5_amplitude_confirm')
 p.add_argument('--ep-table',type=Path,default=ROOT/'results/pass_gqc_r2_extended/ep_table.csv')
 p.add_argument('--counts',type=int,nargs='+',choices=[1,4,8,16,32],default=[1,4,8,16,32])
 p.add_argument('--run',action='store_true');a=p.parse_args()
 points=[r for r in read(a.points) if int(r['n_dimers']) in a.counts]
 if not points or len({(int(r['n_dimers']),r['task']) for r in points})!=len(points):p.error('Empty or duplicate candidate points')
 jobs={}
 for r in points:jobs.setdefault((int(r['n_dimers']),float(r['scale'])),[]).append(r['task'])
 for (n,s),tasks in sorted(jobs.items()):print(f'{n} dimers, scale={s:.12g}, seeds42/43: {tasks}',flush=True)
 print(f'{2*len(jobs)} new circuit/seed settings; seed44 reused.',flush=True)
 if not a.run:print('Plan only. Add --run.');return
 worker=ROOT/'src/run_gqc_amplitude_pilot.py'
 if not worker.exists():p.error('Keep the working amplitude pilot installed')
 baseline=read(a.baseline);records=[]
 # Validate all seed44 data BEFORE any simulation starts.
 for r in points:records.extend(checked(baseline,int(r['n_dimers']),r['task'],float(r['scale']),44))
 a.output.mkdir(parents=True,exist_ok=True);lock=(a.output/'.confirm.lock').open('a')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:p.error('Another confirmation process is active')
 cfg=dict(points_sha256=hashlib.sha256(a.points.read_bytes()).hexdigest(),baseline_sha256=hashlib.sha256(a.baseline.read_bytes()).hexdigest(),ep_sha256=hashlib.sha256(a.ep_table.read_bytes()).hexdigest(),worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest(),controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seeds=[42,43,44])
 marker=a.output/'confirmation_config.json'
 if marker.exists() and json.loads(marker.read_text())!=cfg:p.error('Inputs/source changed; use a different output')
 marker.write_text(json.dumps(cfg,indent=2)+'\n')
 # Preserve completed summaries from earlier subset invocations.
 existing=a.output/'selected_seed_results.csv';prior=read(existing) if existing.exists() else []
 current={(r['n_dimers'],r['task']) for r in records}
 records.extend(dict(n_dimers=int(r['n_dimers']),task=r['task'],scale=float(r['scale']),xi2_A=float(r['xi2_A']),xi2_B=float(r['xi2_B']),seed=int(r['seed']),window=int(r['window']),validation_nrmse=float(r['validation_nrmse']),test_nrmse=float(r['test_nrmse'])) for r in prior if (int(r['n_dimers']),r['task']) not in current)
 for (n,s),names in sorted(jobs.items()):
  for seed in [42,43]:
   for task in ['integral','fourier']:
    requested=[name for name in names if (name=='fourier')==(task=='fourier')]
    if not requested:continue
    dest=a.output/f'seed_{seed}'/f'scale_{s:.12g}'/f'count_{n}'
    args=['--design-indices','5','--counts',str(n),'--seeds',str(seed),'--xi2',repr(.5*s),repr(2*s),'--encodings','amplitude','--symbols','3000','--washout','200','--split-gap','192','--cycles-per-symbol','1','--amplitude','0.0001','--k','8','--points-per-symbol','16','--windows',*[str(v) for v in WINDOWS],'--output',str(dest.resolve()),'--ep-table',str(a.ep_table.resolve())]
    env=dict(os.environ,GQC_PILOT_EVENTS=str((a.output/'timing_events.jsonl').resolve()),GQC_PILOT_META=json.dumps(dict(design=5,n_dimers=n,seed=seed,scale=s,task=task)))
    subprocess.run([sys.executable,'-u',str(worker),'--worker',*args],cwd=ROOT,env=env,check=True)
    raw=read(dest/'design_5'/task/'summary.csv')
    for name in requested:records.extend(checked(raw,n,name,s,seed))
    report(a.output,records)
 print(f'Complete: {a.output/"confirmed_window_stats.csv"}',flush=True)

if __name__=='__main__':
 try:main()
 except KeyboardInterrupt:sys.exit(130)
 except subprocess.CalledProcessError as e:sys.exit(e.returncode if e.returncode>0 else 1)
