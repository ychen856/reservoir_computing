#!/usr/bin/env python3
"""Compare dimer counts for each benchmark using test mean and sample SD."""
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

def panel(ax,rows,seeds,yscale):
 counts=sorted({int(r['n_dimers']) for r in rows});xs=np.arange(len(counts));means=[];sds=[]
 for n in counts:
  vals=np.array([float(r['test']) for r in rows if int(r['n_dimers'])==n]);means.append(vals.mean());sds.append(vals.std(ddof=1) if len(vals)>1 else 0.)
 colors=['#0072B2','#E69F00','#009E73','#D55E00','#CC79A7']
 ax.bar(xs,means,yerr=sds,capsize=4,width=.62,color=[colors[i%len(colors)] for i in range(len(counts))],edgecolor='black',linewidth=.9,error_kw={'elinewidth':1.2},zorder=2)
 metric=rows[0]['metric'];ax.set_xticks(xs,[str(n) for n in counts]);ax.set_xlabel('Number of dimers');ax.set_ylabel('Test '+metric.upper());ax.set_title(rows[0]['task']);ax.grid(axis='y',alpha=.25,zorder=0);ax.set_axisbelow(True)
 if metric=='accuracy':ax.set_ylim(0,1.05)
 elif yscale=='log':
  if any(float(r['test'])<=0 for r in rows) or any(m-s<=0 for m,s in zip(means,sds)):raise ValueError('Log scale requires positive scores and mean-SD; use --yscale linear')
  ax.set_yscale('log')
 else:ax.set_ylim(bottom=0)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--roots',type=Path,nargs='+',default=[Path('results/pass_gqc/design5_optimal_search')]);p.add_argument('--output',type=Path,default=Path('results/pass_gqc/paper_results/design5_benchmark_plots'))
 p.add_argument('--counts',type=int,nargs='+');p.add_argument('--tasks',nargs='+');p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);p.add_argument('--yscale',choices=['linear','log'],default='linear');a=p.parse_args()
 if len(set(a.seeds))!=len(a.seeds):p.error('Duplicate seeds')
 records=scan(a.roots,a.counts,a.tasks)
 if not records:p.error('No matching Design5 checkpoints; check --roots')
 chosen,audit=choose(records,a.seeds);groups=defaultdict(list)
 for r in chosen:groups[r['task']].append(r)
 if a.tasks and set(a.tasks)-set(groups):p.error('Some requested tasks lack complete seed groups')
 if not groups:p.error('No complete seed groups')
 for task,rows in groups.items():
  present={int(r['n_dimers']) for r in rows}
  if a.counts and set(a.counts)-present:p.error(f'{task}: missing counts {sorted(set(a.counts)-present)}')
 a.output.mkdir(parents=True,exist_ok=True);stats=[]
 plt.rcParams.update({'font.size':11,'axes.linewidth':1.3,'savefig.bbox':'tight'})
 for task,rows in sorted(groups.items()):
  for n in sorted({int(r['n_dimers']) for r in rows}):
   g=sorted([r for r in rows if int(r['n_dimers'])==n],key=lambda r:int(r['seed']));scores=np.array([float(r['test']) for r in g]);vals=np.array([float(r['validation']) for r in g]);var=float(scores.var(ddof=1)) if len(g)>1 else ''
   stats.append(dict(task=task,n_dimers=n,selected_xi2=float(g[0]['xi2']),metric=g[0]['metric'],n_seeds=len(g),validation_mean=float(vals.mean()),test_mean=float(scores.mean()),test_std=float(scores.std(ddof=1)) if len(g)>1 else '',test_variance=var))
  fig,ax=plt.subplots(figsize=(max(4.8,.9*len({r['n_dimers'] for r in rows})+2),4.2));panel(ax,rows,a.seeds,a.yscale);fig.tight_layout()
  for ext in ['png','pdf']:fig.savefig(a.output/(task+'_dimers_statistics.'+ext),dpi=300)
  plt.close(fig)
 # One overview with independent y scales: different benchmark metrics are not pooled.
 cols=min(3,len(groups));nr=math.ceil(len(groups)/cols);fig,axes=plt.subplots(nr,cols,figsize=(5*cols,4*nr),squeeze=False)
 for ax,(task,rows) in zip(axes.flat,sorted(groups.items())):panel(ax,rows,a.seeds,a.yscale)
 for ax in list(axes.flat)[len(groups):]:ax.set_visible(False)
 fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(a.output/('all_benchmarks_statistics.'+ext),dpi=300)
 plt.close(fig)
 write(a.output/'benchmark_statistics.csv',stats);write(a.output/'candidate_coverage.csv',audit)
 exported=[{k:v for k,v in r.items() if k!='_directory'}|{'checkpoint_directory':r['_directory']} for r in chosen];write(a.output/'selected_seed_scores.csv',exported)
 (a.output/'plot_config.json').write_text(json.dumps(dict(roots=[str(r.resolve()) for r in a.roots],seeds=a.seeds,counts=a.counts,tasks=a.tasks,yscale=a.yscale,selection='best mean validation xi2 per benchmark/count across specified seeds; test only evaluated after selection',error_bars='sample SD (ddof=1), not confidence intervals'),indent=2)+'\n')
 print(f'Complete: {len(groups)} task comparisons plus overview at {a.output}')
if __name__=='__main__':
 try:main()
 except (ValueError,OSError,KeyError) as e:sys.exit(str(e))
