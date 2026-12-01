#!/usr/bin/env python3
"""Read-only benchmark plots from Design5 complete.json + saved predictions."""
import argparse,csv,hashlib,json,math,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,rows):
 if not rows:return
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def prediction(row):return Path(row['_directory'])/(row['method']+'_test.npz')
def validate_checkpoint(row):
 directory=Path(row['_directory']);meta=json.loads((directory/'complete.json').read_text())
 for name in [row['method']+'_test.npz','targets.npz']:
  if name not in meta['files'] or digest(directory/name)!=meta['files'][name]:raise ValueError(f'Invalid checkpoint hash: {directory/name}')
def scan(roots,counts,tasks):
 records=[];seen=set()
 for root in roots:
  if not root.is_dir():raise ValueError(f'Result root does not exist: {root}')
  for marker in sorted(root.rglob('complete.json')):
   if marker.resolve() in seen:continue
   seen.add(marker.resolve());meta=json.loads(marker.read_text())
   for row in meta.get('rows',[]):
    if row.get('method')!='reservoir' or int(row.get('design_index',-1))!=5 or row.get('mode')!='graphene' or row.get('topology')!='open':continue
    if counts and int(row['n_dimers']) not in counts:continue
    if tasks and row['task'] not in tasks:continue
    if not all(math.isfinite(float(row[k])) for k in ['validation','test','xi2']):raise ValueError(f'Nonfinite result: {marker}')
    records.append(dict(row,_directory=str(marker.parent.resolve())))
 return records

def choose(records,seeds):
 # Repeated rounds contain the same condition; use the lexically first path,
 # checking agreement rather than counting repeated rounds as extra seeds.
 unique={}
 for r in records:
  if int(r['seed']) not in seeds:continue
  k=(int(r['n_dimers']),r['task'],float(r['xi2']),int(r['seed']))
  if k in unique:
   old=unique[k]
   if old['metric']!=r['metric'] or any(not math.isclose(float(old[v]),float(r[v]),rel_tol=1e-5,abs_tol=1e-9) for v in ['validation','test']):raise ValueError(f'Conflicting repeated condition {k}; narrow --roots to matching runs')
  else:unique[k]=r
 groups=defaultdict(list)
 for (n,t,x,seed),r in unique.items():groups[(n,t,x)].append(r)
 options=defaultdict(list);audit=[]
 for (n,t,x),runs in sorted(groups.items()):
  complete={int(r['seed']) for r in runs}==set(seeds)
  audit.append(dict(n_dimers=n,task=t,xi2=x,seeds=','.join(str(r['seed']) for r in runs),complete_seed_group=complete))
  if complete:options[(n,t)].append(runs)
 selected=[]
 for key,choices in sorted(options.items()):
  metrics={r['metric'] for g in choices for r in g}
  if len(metrics)!=1:raise ValueError(f'Mixed metrics: {key}')
  accuracy=next(iter(metrics))=='accuracy'
  best=min(choices,key=lambda g:((-1 if accuracy else 1)*np.mean([float(r['validation']) for r in g]),float(g[0]['xi2'])))
  selected.extend(best)
 missing=set((n,t) for n,t,x in groups)-set(options)
 if missing:raise ValueError(f'No complete seed group for {sorted(missing)}')
 return selected,audit

def load_arrays(row):
 validate_checkpoint(row)
 with np.load(prediction(row),allow_pickle=False) as z:
  required=['y_test','y_test_pred','test_indices']
  if any(k not in z.files for k in required):raise ValueError(f'Expected keys {required}; got {z.files} at {prediction(row)}')
  y=z['y_test'];pred=z['y_test_pred'];idx=z['test_indices']
 original_shapes=(y.shape,pred.shape,idx.shape)
 def columns(v):
  if v.ndim==1:return v[:,None]
  if v.ndim==2:return v
  raise ValueError(f'Unsupported array rank at {prediction(row)}; target/prediction/index shapes={original_shapes}')
 y=columns(y);pred=columns(pred)
 if idx.ndim==2 and idx.shape[1]==1:idx=idx[:,0]
 if y.shape!=pred.shape or idx.ndim!=1 or len(idx)!=len(y):raise ValueError(f'Unaligned arrays at {prediction(row)}; target/prediction/index shapes={original_shapes}')
 if not np.issubdtype(idx.dtype,np.integer):raise ValueError(f'Noninteger indices at {prediction(row)}')
 if not np.isfinite(y).all() or not np.isfinite(pred).all():raise ValueError(f'Nonfinite prediction arrays: {prediction(row)}')
 with np.load(Path(row['_directory'])/'targets.npz',allow_pickle=False) as z:
  saved_idx=z['test_indices'].reshape(-1)
  truth=columns(z['y'][idx])
  if not np.array_equal(idx,saved_idx) or y.shape!=truth.shape or not np.allclose(y,truth,rtol=1e-10,atol=1e-12):raise ValueError(f'Target/index alignment mismatch: {prediction(row)}')
 return y,pred,idx

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--roots',type=Path,nargs='+',default=[Path('results/pass_gqc/design5_optimal_search')],help='Search existing benchmark output roots recursively')
 p.add_argument('--output',type=Path,default=Path('results/pass_gqc/paper_results/design5_benchmark_plots'))
 p.add_argument('--counts',type=int,nargs='+');p.add_argument('--tasks',nargs='+',help='Exact task names, e.g. henon narma10 rossler mackey_glass_horizon20')
 p.add_argument('--selection-seeds',type=int,nargs='+',default=[42,43,44]);p.add_argument('--display-seed',type=int,default=44)
 p.add_argument('--start',type=int,default=0,help='Offset into test sequence; fixed for every plot');p.add_argument('--length',type=int,default=200)
 a=p.parse_args()
 if a.start<0 or a.length<1 or len(set(a.selection_seeds))!=len(a.selection_seeds):p.error('Invalid interval or duplicate selection seeds')
 if a.display_seed not in a.selection_seeds:p.error('--display-seed must be one of --selection-seeds')
 records=scan(a.roots,a.counts,a.tasks)
 if not records:p.error('No matching Design5 benchmark checkpoints found; specify existing --roots')
 selected,audit=choose(records,a.selection_seeds)
 if a.tasks and set(a.tasks)-{r['task'] for r in selected}:p.error('Some requested tasks have no complete seed groups')
 if a.counts and set(a.counts)-{int(r['n_dimers']) for r in selected}:p.error('Some requested counts have no complete seed groups')
 # Validate all chosen seeds before creating figures. No fitting/simulation occurs.
 arrays={};stats=[];groups=defaultdict(list)
 for r in selected:
  key=(int(r['n_dimers']),r['task'],int(r['seed']));arrays[key]=load_arrays(r);groups[key[:2]].append(r)
 a.output.mkdir(parents=True,exist_ok=True)
 plt.rcParams.update({'font.size':11,'axes.linewidth':1.3,'savefig.bbox':'tight'})
 for (n,t),runs in sorted(groups.items()):
  row=next(r for r in runs if int(r['seed'])==a.display_seed);metric=row['metric'];x=float(row['xi2']);tests=np.array([float(r['test']) for r in runs]);vals=np.array([float(r['validation']) for r in runs])
  stats.append(dict(n_dimers=n,task=t,xi2=x,metric=metric,n_seeds=len(runs),validation_mean=vals.mean(),test_mean=tests.mean(),test_std=tests.std(ddof=1) if len(runs)>1 else '',display_seed=a.display_seed,display_test_metric=row['test'],prediction_file=str(prediction(row))))
  stem=a.output/f'{n}dimers_{t}'
  y,pred,idx=arrays[(n,t,a.display_seed)]
  write(Path(str(stem)+'_test_predictions.csv'),[dict(symbol_index=int(i),component=j,target=float(v[j]),prediction=float(q[j]),residual=float(q[j]-v[j])) for i,v,q in zip(idx,y,pred) for j in range(y.shape[1])])
  if metric=='accuracy':
   fig,ax=plt.subplots(figsize=(5,4));sd=tests.std(ddof=1) if len(tests)>1 else 0
   ax.bar([0],[tests.mean()],yerr=[sd],capsize=5,color='#0072B2');ax.scatter(np.zeros(len(tests)),tests,color='black',s=20,zorder=3)
   ax.set(xticks=[0],xticklabels=[f'{n} dimers'],ylabel='Test accuracy',ylim=(0,1.05),title=f'{t}; xi2={x:g}')
   fig.tight_layout();fig.savefig(str(stem)+'.png',dpi=300);fig.savefig(str(stem)+'.pdf');plt.close(fig)
  else:
   yy,pp=y,pred
   for component in range(yy.shape[1]):
    y,pred=yy[:,component],pp[:,component]
    component_stem=Path(str(stem)+(f'_component{component}' if yy.shape[1]>1 else ''))
    if a.start>=len(y):raise ValueError(f'--start exceeds test length for {n}/{t}')
    sl=slice(a.start,min(a.start+a.length,len(y)));fig,axes=plt.subplots(3,1,figsize=(8,7),gridspec_kw={'height_ratios':[2,1,1.4]})
    axes[0].plot(idx[sl],y[sl],color='black',lw=1.5,label='Ground truth');axes[0].plot(idx[sl],pred[sl],color='#D55E00',lw=1.1,ls='--',label='Reservoir prediction');axes[0].legend();axes[0].set(ylabel='Target / prediction',title=f'{t}; {n} dimers; xi2={x:g}; seed={a.display_seed}\nFull-test {metric}={float(row["test"]):.5g}')
    axes[1].plot(idx[sl],pred[sl]-y[sl],color='#0072B2',lw=.9);axes[1].axhline(0,color='black',lw=.6);axes[1].set(xlabel='Symbol index (target aligned)',ylabel='Residual')
    axes[2].scatter(y,pred,s=5,alpha=.45,color='#0072B2');lo=min(y.min(),pred.min());hi=max(y.max(),pred.max());axes[2].plot([lo,hi],[lo,hi],color='black',ls='--',lw=1);axes[2].set(xlabel='Ground truth (full test)',ylabel='Prediction')
    for ax in axes:ax.grid(alpha=.2)
    if yy.shape[1]>1:axes[0].set_title(axes[0].get_title()+f'; component={component}')
    fig.tight_layout();fig.savefig(str(component_stem)+'.png',dpi=300);fig.savefig(str(component_stem)+'.pdf');plt.close(fig)
 write(a.output/'selected_benchmark_stats.csv',stats);write(a.output/'candidate_coverage.csv',audit)
 (a.output/'plot_config.json').write_text(json.dumps(dict(roots=[str(r.resolve()) for r in a.roots],selection_seeds=a.selection_seeds,display_seed=a.display_seed,start=a.start,length=a.length,selection='mean validation; same seeds required; accuracy maximize, error minimize; smaller xi2 tie'),indent=2)+'\n')
 print(f'Complete: {len(stats)} benchmark/count figures at {a.output}')
 print('Scores in titles are saved full-test metrics, not metrics on the displayed segment.')
if __name__=='__main__':
 try:main()
 except (ValueError,OSError,KeyError) as e:sys.exit(str(e))
