#!/usr/bin/env python3
"""Confirm frozen per-window Design5 settings; no damping search."""
import argparse,csv,fcntl,hashlib,json,math,os,subprocess,sys
from pathlib import Path
from statistics import mean,stdev
ROOT=Path(__file__).resolve().parents[1]
WINDOWS=[4,8,12,16,20,24,28,32,40,48,56,64,72,80,88,96,104,112,120,128,132,136,144,160,192]
TASKS=['integral_order1','integral_order2','fourier']
MINUTES={1:1.10,4:3.68,8:7.13,16:12.20,32:22.34}
def read(p):
 with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,rows):
 if not rows:return
 tmp=p.with_suffix('.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
 os.replace(tmp,p)
def load_points(p):
 rows=read(p);out=[];keys=set()
 for r in rows:
  n=int(r['n_dimers']);t=r['task'];w=int(r['window']);s=float(r['scale']);key=(n,t,w)
  if n not in MINUTES or t not in TASKS or w not in WINDOWS or key in keys:raise ValueError(f'Invalid/duplicate point: {key}')
  if int(r['seed'])!=44 or not math.isfinite(s) or s<=0:raise ValueError('Expected seed44 and positive scale')
  if not math.isclose(float(r['xi2_A']),s*.5,rel_tol=1e-10) or not math.isclose(float(r['xi2_B']),s*2,rel_tol=1e-10):raise ValueError('Unexpected A/B ratio')
  v=float(r['validation_nrmse']);test=float(r['test_nrmse']);worst=float(r['test_worst_bin_nrmse']) if t=='fourier' else None
  if not all(math.isfinite(x) and x>=0 for x in [v,test]+([worst] if worst is not None else [])):raise ValueError('Invalid point score')
  keys.add(key);out.append(dict(n_dimers=n,task=t,window=w,scale=s,xi2_A=s*.5,xi2_B=s*2,seed=44,validation_nrmse=v,test_nrmse=test,test_worst_bin_nrmse=worst))
 expected={(n,t,w) for n in MINUTES for t in TASKS for w in WINDOWS}
 if keys!=expected:raise ValueError('Expected complete frozen table: 375 points')
 return out

def extract(raw,point,seed):
 matches=[r for r in raw if int(r['n_dimers'])==point['n_dimers'] and r['task']==point['task'] and int(r['window'])==point['window'] and int(r['seed'])==seed and math.isclose(float(r['xi2_A']),point['xi2_A'],rel_tol=1e-12) and math.isclose(float(r['xi2_B']),point['xi2_B'],rel_tol=1e-12)]
 if len(matches)!=1:raise ValueError('Missing/duplicate matching worker result')
 r=matches[0]
 if int(r['design_index'])!=5 or r['encoding']!='amplitude':raise ValueError('Unexpected design/encoding')
 fft=point['task']=='fourier';v=float(r['validation_complex_nrmse']) if fft else math.sqrt(float(r['validation_nmse']));t=float(r['test_complex_nrmse']) if fft else float(r['test_nrmse']);wb=float(r['test_worst_bin_nrmse']) if fft else None
 if not all(math.isfinite(x) and x>=0 for x in [v,t]+([wb] if wb is not None else [])):raise ValueError('Invalid worker score')
 return dict(point,seed=seed,validation_nrmse=v,test_nrmse=t,test_worst_bin_nrmse=wb)

def report(out,records,plot=False):
 rows=sorted(records.values(),key=lambda r:(r['n_dimers'],r['task'],r['window'],r['seed']));write(out/'selected_seed_results.csv',rows)
 for seeds,name in [({42,43},'independent_window_stats.csv'),({42,43,44},'combined_window_stats.csv')]:
  stats=[]
  for key in sorted({(r['n_dimers'],r['task'],r['window']) for r in rows}):
   g=[r for r in rows if (r['n_dimers'],r['task'],r['window'])==key and r['seed'] in seeds]
   if {r['seed'] for r in g}!=seeds:continue
   z={k:g[0][k] for k in ['n_dimers','task','window','scale','xi2_A','xi2_B']};z.update(n_seeds=len(g),seeds=','.join(map(str,sorted(seeds))),includes_tuning_seed=44 in seeds)
   for metric in ['validation_nrmse','test_nrmse']+(['test_worst_bin_nrmse'] if key[1]=='fourier' else []):
    vals=[r[metric] for r in g];z[metric+'_mean']=mean(vals);z[metric+'_std']=stdev(vals)
   stats.append(z)
  write(out/name,stats)
  if plot and stats:
   import matplotlib
   matplotlib.use('Agg')
   import matplotlib.pyplot as plt
   for task,metric in [(t,'test_nrmse') for t in TASKS]+[('fourier','test_worst_bin_nrmse')]:
    fig,ax=plt.subplots(figsize=(7,5))
    for n in MINUTES:
     g=sorted([r for r in stats if r['n_dimers']==n and r['task']==task],key=lambda r:r['window'])
     if g:ax.errorbar([r['window'] for r in g],[r[metric+'_mean'] for r in g],yerr=[r[metric+'_std'] for r in g],fmt='o-',markersize=3,capsize=2,label=f'{n} dimers')
    ax.set(yscale='log',xlabel='Window (# symbols)',ylabel='NRMSE',title=f'{task}: '+('seeds 42,43' if 44 not in seeds else 'seeds 42,43,44 (44 used for tuning)'))
    ax.axhline(.1,color='k',ls=':');ax.grid(True,which='both',alpha=.25);ax.legend();fig.tight_layout()
    stem=out/(name.removesuffix('_window_stats.csv')+'_'+task+'_'+metric)
    fig.savefig(str(stem)+'.png',dpi=220);fig.savefig(str(stem)+'.pdf');plt.close(fig)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--points',type=Path,default=ROOT/'per_window_selected_points.csv')
 p.add_argument('--output',type=Path,default=ROOT/'results/pass_gqc/design5_per_window_confirm')
 p.add_argument('--reuse',type=Path,default=ROOT/'results/pass_gqc/design5_amplitude_confirm',help='Previous fixed-curve confirmation output; omit reuse via --no-reuse')
 p.add_argument('--no-reuse',action='store_true');p.add_argument('--ep-table',type=Path,default=ROOT/'results/pass_gqc_r2_extended/ep_table.csv')
 p.add_argument('--counts',nargs='+',type=int,choices=list(MINUTES),default=list(MINUTES));p.add_argument('--run',action='store_true');p.add_argument('--plot',action='store_true');a=p.parse_args()
 points=load_points(a.points);active=[r for r in points if r['n_dimers'] in a.counts];jobs={}
 for r in active:jobs.setdefault((r['n_dimers'],r['scale']),[]).append(r)
 for (n,s),g in sorted(jobs.items()):print(f'{n} dimers s={s:.12g}, seeds42/43, {len(g)} selected points',flush=True)
 minutes=2*sum(MINUTES[n] for n,s in jobs)
 print(f'{2*len(jobs)} circuit/seed settings; cold-cache baseline {minutes/60:.2f} h (before resume/reuse).',flush=True)
 if not a.run:print('Plan only. Add --run.');return
 worker=ROOT/'src/run_gqc_amplitude_pilot.py';common=ROOT/'src/gqc_open_ab_windowed.py'
 if not worker.exists() or not common.exists():p.error('Install the existing amplitude pilot and GQC_Open_AB_Windowed first')
 a.output.mkdir(parents=True,exist_ok=True);lock=(a.output/'.confirm.lock').open('a')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:p.error('Another process is using this confirmation output')
 # Freeze input, controller, circuit source and EP table across all count subsets.
 sources=[worker,common,Path(__file__)]+sorted((ROOT/'src/pass_gqc').glob('*.py'))+sorted((ROOT/'src/circuits').glob('*.py'))
 cfg=dict(points_sha256=sha(a.points),ep_sha256=sha(a.ep_table),source_sha256={str(f.relative_to(ROOT)):sha(f) for f in sources},reuse=str(a.reuse.resolve()) if not a.no_reuse else None,seeds=[42,43,44])
 marker=a.output/'confirmation_config.json'
 if marker.exists() and json.loads(marker.read_text())!=cfg:p.error('Frozen input/source changed; restore original files or choose a new --output')
 if not marker.exists():marker.write_text(json.dumps(cfg,indent=2)+'\n')
 records={}
 existing=a.output/'selected_seed_results.csv'
 if existing.exists():
  for r in read(existing):
   z=dict(r)
   for k in ['n_dimers','window','seed']:z[k]=int(z[k])
   for k in ['scale','xi2_A','xi2_B','validation_nrmse','test_nrmse']:z[k]=float(z[k])
   z['test_worst_bin_nrmse']=float(z['test_worst_bin_nrmse']) if z.get('test_worst_bin_nrmse') else None
   records[(z['n_dimers'],z['task'],z['window'],z['seed'])]=z
 for r in points:records[(r['n_dimers'],r['task'],r['window'],44)]=r
 for (n,s),g in sorted(jobs.items()):
  for seed in [42,43]:
   for task in ['integral','fourier']:
    wanted=[r for r in g if (r['task']=='fourier')==(task=='fourier')]
    if not wanted:continue
    dest=a.output/f'seed_{seed}'/f'scale_{s:.12g}'/f'count_{n}'
    old=a.reuse/f'seed_{seed}'/f'scale_{s:.12g}'/f'count_{n}'
    # Execute the original worker even for cached runs: it validates its protocol,
    # source hashes, feature hashes and window checkpoints before reuse.
    if not a.no_reuse and (old/'design_5'/task/'summary.csv').exists():dest=old
    args=['--design-indices','5','--counts',str(n),'--seeds',str(seed),'--xi2',repr(.5*s),repr(2*s),'--encodings','amplitude','--symbols','3000','--washout','200','--split-gap','192','--cycles-per-symbol','1','--amplitude','0.0001','--k','8','--points-per-symbol','16','--windows',*map(str,WINDOWS),'--output',str(dest.resolve()),'--ep-table',str(a.ep_table.resolve())]
    env=dict(os.environ,GQC_PILOT_EVENTS=str((a.output/'timing_events.jsonl').resolve()),GQC_PILOT_META=json.dumps(dict(design=5,n_dimers=n,seed=seed,scale=s,task=task)))
    subprocess.run([sys.executable,'-u',str(worker),'--worker',*args],cwd=ROOT,env=env,check=True)
    raw=read(dest/'design_5'/task/'summary.csv')
    for r in wanted:
     z=extract(raw,r,seed);records[(n,r['task'],r['window'],seed)]=z
    report(a.output,records)
 report(a.output,records,a.plot)
 print(f'Complete. Statistics: {a.output}',flush=True)
if __name__=='__main__':
 try:main()
 except KeyboardInterrupt:sys.exit(130)
 except subprocess.CalledProcessError as e:sys.exit(e.returncode if e.returncode>0 else 1)
