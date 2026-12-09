#!/usr/bin/env python3
"""Train class/IQ QAM readouts from cached features; validation selects map, ridge, xi2."""
import argparse,csv,fcntl,json,math,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.linalg import svd
from gqc_qam_awgn_isi_tools import sha,save_json,save_npz,constellation,map_fit,mapped,predict,decide,evm
RIDGES=[0.,1e-10,1e-8,1e-6,1e-4,.01,.1,1.,10.,100.,1000.,10000.,100000.,1000000.]
def write(path,rows):
 if not rows:
  if path.exists():path.unlink()
  return
 fields=list(dict.fromkeys(k for r in rows for k in r));tmp=path.with_suffix('.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 tmp.replace(path)
def fit(x,y,xv,yv,z,degrees,ridges):
 candidates=[];winners={};merits={}
 for degree in degrees:
  xm,state=map_fit(x,degree);vm=mapped(xv,state);mu=xm.mean(0)
  u,s,vt=svd(xm-mu,full_matrices=False,check_finite=False);tol=np.finfo(float).eps*max(xm.shape)*(s[0] if len(s) else 0.)
  for kind,target in [('class',np.eye(len(z))[y]),('iq',np.column_stack([z[y].real,z[y].imag]))]:
   ym=target.mean(0);proj=u.T@(target-ym)
   for ridge in ridges:
    factors=np.zeros_like(s)
    if ridge==0:np.divide(1.,s,out=factors,where=s>tol)
    else:factors=s/(s*s+ridge)
    weights=(vt.T*factors)@proj;bias=ym-mu@weights;val=vm@weights+bias;acc=float(np.mean(decide(val,kind,z)==yv));ve=evm(val,np.column_stack([z[yv].real,z[yv].imag])) if kind=='iq' else None
    candidates.append(dict(kind=kind,degree=degree,ridge=ridge,validation_accuracy=acc,validation_evm=ve))
    family='tuned_linear' if degree==1 else 'best_elementwise_poly';key=(kind,family)
    merit=(acc,-ve if ve is not None else 0.,-degree,ridge)
    if key not in merits or merit>merits[key]:
     merits[key]=merit;winners[key]=dict(**state,weights=weights,bias=bias,kind=np.array(kind),ridge=np.array(ridge),validation_accuracy=np.array(acc),validation_evm=np.array(ve if ve is not None else np.nan))
 return candidates,winners

def data_train(path,prefix,order):
 with np.load(path,allow_pickle=False) as d:
  result=[]
  for split in ['train','validation']:
   x=d[prefix+'_'+split];y=d['y_'+split]
   if x.ndim!=2 or y.shape!=(len(x),) or not np.isfinite(x).all() or not np.issubdtype(y.dtype,np.integer) or set(y)!=set(range(order)):raise ValueError(f'Invalid {split} arrays at {path}')
   result.extend([x,y])
 return result

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--features',type=Path,default=Path('results/pass_gqc/qam256_d5_awgn_isi'));p.add_argument('--output',type=Path,default=Path('results/pass_gqc/qam256_d5_awgn_isi_readout'))
 p.add_argument('--counts',type=int,nargs='+',default=[1]);p.add_argument('--orders',type=int,nargs='+',choices=[16,64,256,1024],default=[256]);p.add_argument('--conditions',nargs='+',choices=['clean','awgn','isi','awgn_isi'],default=['awgn_isi']);p.add_argument('--seeds',type=int,nargs='+',default=[42]);p.add_argument('--xi2',type=float,nargs='+',default=[.5]);p.add_argument('--degrees',type=int,nargs='+',default=[1,2,3,4]);p.add_argument('--ridges',type=float,nargs='+',default=RIDGES);p.add_argument('--validation-only',action='store_true');p.add_argument('--plot',action='store_true');a=p.parse_args()
 if min(a.degrees)<1 or max(a.degrees)>4 or not 1 in a.degrees or not any(d>1 for d in a.degrees) or not np.isfinite(a.ridges).all() or min(a.ridges)<0:p.error('Use degrees including1 and at least one of2,3,4; finite nonnegative ridges')
 for values in [a.seeds,a.xi2,a.counts,a.orders,a.conditions,a.degrees,a.ridges]:
  if len(set(values))!=len(values):p.error('Duplicate argument values')
 a.output.mkdir(parents=True,exist_ok=True);lock=(a.output/'.readout.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 files=[];identities=set();protocols=set()
 for f in sorted(a.features.rglob('features.npz')):
  m=json.loads(f.with_name('metadata.json').read_text())
  if m.get('modulation')!='square_qam' or m['design_index']!=5 or m['topology']!='open':continue
  if m['n_dimers'] not in a.counts or m['order'] not in a.orders or m['condition'] not in a.conditions or m['seed'] not in a.seeds or m['xi2'] not in a.xi2:continue
  marker=json.loads(f.with_name('.complete.json').read_text())
  if marker['sha256']!=sha(f):raise ValueError(f'Feature checksum mismatch at {f}')
  key=(m['n_dimers'],m['order'],m['condition'],m['xi2'],m['seed'])
  if key in identities:raise ValueError(f'Duplicate feature identity: {key}')
  identities.add(key)
  with np.load(f,allow_pickle=False) as d:
   if str(d['fingerprint'].item())!=marker['fingerprint']:raise ValueError('Feature identity mismatch')
  protocols.add(json.dumps({k:v for k,v in m.items() if k not in ['n_dimers','seed','xi2','order','condition']},sort_keys=True));files.append((f,m))
 if len(protocols)>1:raise ValueError('Mixed physical/source protocols; separate runs before comparing')
 if not files:p.error('No complete matching QAM features found')
 signature=dict(degrees=a.degrees,ridges=a.ridges,script_sha256=sha(Path(__file__)),helper_sha256=sha(Path(__file__).with_name('gqc_qam_awgn_isi_tools.py')));records=[];references={}
 for f,m in files:
  z=constellation(m['order']);identity={k:m[k] for k in ['design_index','n_dimers','order','condition','xi2','seed']}
  for source,prefix in [('reservoir','X'),('input_only','raw')]:
   key=__import__('hashlib').sha256(str(f.resolve()).encode()).hexdigest()[:20];dest=a.output/'fits'/key/source;dest.mkdir(parents=True,exist_ok=True);marker=dest/'complete.json';fp=dict(**signature,feature_sha256=sha(f));cached=json.loads(marker.read_text()) if marker.exists() else {};good=cached.get('fingerprint')==fp
   if good:
    try:good=all(sha(dest/name)==h for name,h in cached['models'].items())
    except (OSError,KeyError):good=False
   if not good:
    x,y,xv,yv=data_train(f,prefix,m['order']);grid,models=fit(x,y,xv,yv,z,a.degrees,a.ridges);write(dest/'validation_grid.csv',grid);hashes={}
    for (kind,family),model in models.items():
     name=f'{kind}_{family}.npz';save_npz(dest/name,**model);hashes[name]=sha(dest/name)
    save_json(marker,dict(fingerprint=fp,models=hashes));cached=json.loads(marker.read_text());print('Fit:',f,source,flush=True)
   else:print('Reuse:',f,source,flush=True)
   for name in cached['models']:
    with np.load(dest/name,allow_pickle=False) as model:
     kind=str(model['kind'].item());family='tuned_linear' if int(model['degree'])==1 else 'best_elementwise_poly'
     records.append(dict(**identity,source=source,kind=kind,readout=family,degree=int(model['degree']),ridge=float(model['ridge']),validation_accuracy=float(model['validation_accuracy']),validation_evm=float(model['validation_evm']) if kind=='iq' else None,features_path=str(f.resolve()),model_path=str((dest/name).resolve())))
  references[(m['n_dimers'],m['order'],m['condition'],m['seed'])]=(f,m)
 write(a.output/'validation_all.csv',records);selected=[];summary=[];pending=[]
 groups=defaultdict(list)
 for r in records:groups[(r['n_dimers'],r['order'],r['condition'],r['source'],r['kind'],r['readout'])].append(r)
 for n in a.counts:
  for order in a.orders:
   for condition in a.conditions:
    for source in ['reservoir','input_only']:
     for kind in ['class','iq']:
      for family in ['tuned_linear','best_elementwise_poly']:
       group=(n,order,condition,source,kind,family);rows=groups[group];byxi={x:[r for r in rows if r['xi2']==x] for x in a.xi2}
       if any(len(g)!=len(a.seeds) or {r['seed'] for r in g}!=set(a.seeds) for g in byxi.values()):pending.append(dict(n_dimers=n,order=order,condition=condition,source=source,kind=kind,readout=family,status='incomplete_grid'));continue
       best=min(a.xi2,key=lambda x:(-np.mean([r['validation_accuracy'] for r in byxi[x]]),x));chosen=byxi[best];tests=[]
       for r0 in chosen:
        r=dict(r0,selected_xi2=best)
        if not a.validation_only:
         with np.load(r['model_path'],allow_pickle=False) as f:model=dict(f)
         with np.load(r['features_path'],allow_pickle=False) as d:
          x=d[('X' if source=='reservoir' else 'raw')+'_test'];y=d['y_test'];truth=d['iq_test']
         vals=predict(x,model);pred=decide(vals,kind,constellation(order));acc=float(np.mean(pred==y));r.update(test_accuracy=acc,ser=1-acc,n_test=len(y),test_evm=evm(vals,truth) if kind=='iq' else None);tests.append(acc)
         out=Path(r['model_path']).with_name(Path(r['model_path']).stem+'_test.npz');save_npz(out,y=y,prediction=pred,output=vals,target_iq=truth)
         if a.plot and kind=='iq':plot_constellation(out.with_suffix(''),vals,y,constellation(order),f'{n} dimers; {order}QAM {condition}; {source}; {family}; seed {r["seed"]}; xi2={best:g}')
        selected.append(r)
       summary.append(dict(n_dimers=n,order=order,condition=condition,source=source,kind=kind,readout=family,selected_xi2=best,n_seeds=len(chosen),validation_mean=float(np.mean([r['validation_accuracy'] for r in chosen])),test_accuracy_mean=float(np.mean(tests)) if tests else None,test_accuracy_std=float(np.std(tests,ddof=1)) if len(tests)>1 else None,ser_mean=1-float(np.mean(tests)) if tests else None))
 write(a.output/'selected_results.csv',selected);write(a.output/'summary.csv',summary);write(a.output/'pending.csv',pending)
 ref=[]
 if not a.validation_only:
  for (n,order,condition,seed),(f,m) in sorted(references.items()):
   with np.load(f,allow_pickle=False) as d:vals=d['coherent_iq_test'];y=d['y_test'];truth=d['iq_test']
   pred=decide(vals,'iq',constellation(order));ref.append(dict(n_dimers=n,order=order,condition=condition,seed=seed,test_accuracy=float(np.mean(pred==y)),test_evm=evm(vals,truth),note='known carrier full-waveform least squares; no equalization; more samples than raw baseline'))
 write(a.output/'coherent_reference.csv',ref);save_json(a.output/'readout_config.json',dict(**signature,seeds=a.seeds,xi2=a.xi2,counts=a.counts,orders=a.orders,conditions=a.conditions,validation_only=a.validation_only))
 print(f'Complete groups: {len(summary)}; incomplete: {len(pending)}; output: {a.output}',flush=True)
 if pending:sys.exit(2)

def plot_constellation(stem,values,labels,z,title):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(6,5));ax.scatter(values[:,0],values[:,1],c=labels,cmap='tab20',s=9,alpha=.6);ax.scatter(z.real,z.imag,c='black',marker='x',s=55,label='Ideal symbols');ax.set(xlabel='Estimated I',ylabel='Estimated Q',title=title);ax.set_aspect('equal',adjustable='datalim');ax.grid(alpha=.25);fig.tight_layout()#ax.legend();
 for ext in ['png','pdf']:fig.savefig(str(stem)+'.'+ext,dpi=220)
 plt.close(fig)
if __name__=='__main__':
 try:main()
 except KeyboardInterrupt:sys.exit(130)
