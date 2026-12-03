"""QAM waveforms, checkpoints, and training-only preprocessing."""
import hashlib,json,os
from pathlib import Path
import numpy as np

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save_json(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n');os.replace(tmp,path)
def save_npz(path,**arrays):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.npz.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
 os.replace(tmp,path)
def constellation(order=16):
 side=int(np.sqrt(order))
 if side*side!=order or side<2:raise ValueError('Square QAM orders only')
 levels=np.arange(-(side-1),side,2,dtype=float);i,q=np.meshgrid(levels,levels)
 z=(i+1j*q).reshape(-1);return z/np.sqrt(np.mean(abs(z)**2))
def qam_trials(a,order,condition,frequency,seed):
 rng=np.random.default_rng(seed);period=1/frequency;t=np.linspace(0,24*period,24*a.samples_per_cycle+1)
 center=12*period;sigma=(8/6)*period;z=constellation(order);labels=np.repeat(np.arange(order),a.repeats)
 def basis(c):
  d=t-c;env=np.exp(-.5*(d/sigma)**2)
  return a.amplitude*env*np.cos(2*np.pi*frequency*d),-a.amplitude*env*np.sin(2*np.pi*frequency*d)
 bi,bq=basis(center);waves=z[labels].real[:,None]*bi+z[labels].imag[:,None]*bq
 mask=abs(t-center)<=3*sigma
 # Same Gaussian support as MPSK; one noise variance for every QAM symbol.
 ensemble_power=float(np.mean(z.real**2)*np.mean(bi[mask]**2)+np.mean(z.imag**2)*np.mean(bq[mask]**2)+2*np.mean(z.real*z.imag)*np.mean(bi[mask]*bq[mask]))
 if condition not in ['clean','awgn','isi','awgn_isi']:raise ValueError(condition)
 if condition in ['isi','awgn_isi']:
  prev=rng.integers(order,size=len(labels));pi,pq=basis(center-a.isi_spacing_cycles*period)
  waves+=a.isi_tap*(z[prev].real[:,None]*pi+z[prev].imag[:,None]*pq)
 if condition in ['awgn','awgn_isi']:waves+=rng.normal(size=waves.shape)*np.sqrt(ensemble_power*10**(-a.snr_db/10))
 # Known-carrier, full waveform reference (not restricted to the K raw samples).
 design=np.column_stack([bi[mask],bq[mask]])
 coherent=waves[:,mask]@np.linalg.pinv(design).T
 return waves,labels,t,(center,t[-1]),coherent,ensemble_power

def norm_fit(x):
 mu=x.mean(0);sd=x.std(0);return mu,np.where(sd<1e-12,1.,sd)
def map_fit(train,degree):
 mu,sd=norm_fit(train);z=(train-mu)/sd;phi=np.column_stack([z**i for i in range(1,degree+1)])
 pm,ps=norm_fit(phi) if degree>1 else (np.zeros(phi.shape[1]),np.ones(phi.shape[1]))
 return (phi-pm)/ps,dict(base_mean=mu,base_std=sd,map_mean=pm,map_std=ps,degree=np.array(degree))
def mapped(x,m):
 z=(x-m['base_mean'])/m['base_std'];return (np.column_stack([z**i for i in range(1,int(m['degree'])+1)])-m['map_mean'])/m['map_std']
def predict(x,m):return mapped(x,m)@m['weights']+m['bias']
def decide(values,kind,z):
 if kind=='class':return values.argmax(1)
 return abs(values[:,0,None]+1j*values[:,1,None]-z[None,:]).argmin(1)
def evm(values,target):return float(np.sqrt(np.sum((values-target)**2)/np.sum(target**2)))
