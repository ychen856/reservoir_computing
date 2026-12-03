#!/usr/bin/env python3
"""Design5 open square-QAM features with combined AWGN and ISI. Defaults: 256-QAM, 1 dimer, xi2=0.5, seed42."""
import argparse,fcntl,json,os,sys,time,signal,csv,zipfile
from pathlib import Path
import numpy as np
from gqc_qam_awgn_isi_tools import sha,save_json,save_npz,constellation,qam_trials
ROOT=Path(__file__).resolve().parents[1]
def valid_chunk(path,labels,width,k,times):
 try:
  with np.load(path,allow_pickle=False) as d:
   return d['X'].shape==(len(labels),width) and d['raw'].shape==(len(labels),k) and np.array_equal(d['y'],labels) and np.array_equal(d['times'],times) and np.isfinite(d['X']).all() and np.isfinite(d['raw']).all()
 except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile):return False

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=ROOT);p.add_argument('--ep-table',type=Path,default=Path('results/pass_gqc_r2_extended/ep_table.csv'));p.add_argument('--output',type=Path,default=Path('results/pass_gqc/qam256_d5_awgn_isi'))
 p.add_argument('--dimers',nargs='+',type=int,default=[1]);p.add_argument('--orders',nargs='+',type=int,choices=[16,64,256,1024],default=[256]);p.add_argument('--xi2',nargs='+',type=float,default=[.5]);p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--conditions',nargs='+',choices=['clean','awgn','isi','awgn_isi'],default=['awgn_isi'])
 p.add_argument('--repeats',type=int,default=20);p.add_argument('--chunk-size',type=int,default=16);p.add_argument('--k',type=int,default=8);p.add_argument('--samples-per-cycle',type=int,default=16);p.add_argument('--amplitude',type=float,default=.001);p.add_argument('--cycles-per-symbol',type=float,default=.5);p.add_argument('--snr-db',type=float,default=20.);p.add_argument('--isi-tap',type=float,default=.5);p.add_argument('--isi-spacing-cycles',type=float,default=2.);p.add_argument('--run',action='store_true');a=p.parse_args()
 if min(a.dimers+a.seeds)<0 or min(a.dimers)<1 or min(a.repeats,a.chunk_size,a.k)<1 or a.samples_per_cycle<4 or not np.isfinite([*a.xi2,a.amplitude,a.cycles_per_symbol,a.snr_db,a.isi_tap,a.isi_spacing_cycles]).all() or min(*a.xi2,a.amplitude,a.cycles_per_symbol)<=0 or not 0<a.isi_spacing_cycles<12:p.error('Invalid dimensions/timing')
 a.repo=a.repo.resolve();a.output=(a.repo/a.output).resolve();a.ep_table=(a.repo/a.ep_table).resolve();sys.path.insert(0,str(a.repo))
 from src.pass_gqc.common import parser,validate,load_cases
 from src.pass_gqc.application_waveforms import waveform_features
 base=parser('applications',('mpsk',),'mpsk').parse_args(['--ep-table',str(a.ep_table),'--design-indices','5','--modes','graphene','--seeds',*map(str,dict.fromkeys(a.seeds)),'--xi2',*map(str,dict.fromkeys(a.xi2)),'--routing','interleaved','--ordering','age'])
 for k in ['amplitude','cycles_per_symbol','k','samples_per_cycle','repeats','snr_db','isi_tap','isi_spacing_cycles']:setattr(base,k,getattr(a,k))
 jobs=[]
 for n in dict.fromkeys(a.dimers):
  base.n_dimers=n;validate(base)
  for c in load_cases(base):
   if c.design_index!=5 or c.mode!='graphene' or getattr(c,'coupling_l_nh',None) is not None:raise ValueError('Requires Design5 graphene open')
   for order in dict.fromkeys(a.orders):
    for condition in dict.fromkeys(a.conditions):jobs.append((c,order,condition))
 for c,m,ch in jobs:print(f'{m}QAM {ch}, {c.n_dimers} dimers, xi2={c.xi2:g}, seed={c.seed}',flush=True)
 print(f'{len(jobs)} conditions; {a.repeats} repeats/class/split; no simulation without --run.',flush=True)
 if not a.run:return
 a.output.mkdir(parents=True,exist_ok=True);lock=(a.output/'.features.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 paths=set()
 for folder in ['pass_gqc','circuits','simulation','utils','tasks/applications']:paths.update((a.repo/'src'/folder).glob('*.py'))
 paths.add(a.repo/'src/run_passive_gqc_ep_esr.py');paths.add(a.repo/'src/run_passive_gqc_ep.py')
 hashes={str(f.relative_to(a.repo)):sha(f) for f in sorted(paths)}
 code_hash={f.name:sha(f) for f in [Path(__file__),Path(__file__).with_name('gqc_qam_awgn_isi_tools.py')]}
 for c,order,ch in jobs:
  dest=a.output/f'{order}qam_{ch}'/f'{c.n_dimers}dimers'/f'xi2_{c.xi2:g}'/f'seed_{c.seed}';dest.mkdir(parents=True,exist_ok=True)
  cfg=dict(schema=1,modulation='square_qam',design_index=5,mode='graphene',topology='open',n_dimers=c.n_dimers,seed=c.seed,xi2=c.xi2,order=order,condition=ch,**{k:getattr(a,k) for k in ['repeats','chunk_size','k','samples_per_cycle','amplitude','cycles_per_symbol','snr_db','isi_tap','isi_spacing_cycles']},ep_table_sha256=sha(a.ep_table),source_sha256=hashes,runner_sha256=code_hash,routing='interleaved',ordering='age',power_normalization='mean |symbol|^2 = 1; fixed constellation-average AWGN power; Gaussian support +/-3 sigma',protocol='MPSK waveform timing; reset each trial; full-wave coherent reference has more samples than raw baseline')
  meta=dest/'metadata.json'
  if meta.exists() and json.loads(meta.read_text())!=cfg:raise ValueError(f'Configuration/source changed at {dest}; use another output')
  if not meta.exists():save_json(meta,cfg)
  fingerprint=__import__('hashlib').sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest();feature=dest/'features.npz';marker=dest/'.complete.json'
  if feature.exists() and marker.exists():
   old=json.loads(marker.read_text())
   if old.get('fingerprint')==fingerprint and old.get('sha256')==sha(feature):print('Reuse complete:',dest,flush=True);continue
  arrays={};begin=time.monotonic()
  for split_id,split in enumerate(['train','validation','test']):
   waves,y,t,observation,coherent,power=qam_trials(a,order,ch,c.frequency,np.random.SeedSequence([c.seed,split_id]));times=np.linspace(*observation,a.k);xx=[];rr=[]
   for start in range(0,len(y),a.chunk_size):
    end=min(start+a.chunk_size,len(y));path=dest/'checkpoints'/split/f'{start:06d}_{end:06d}.npz'
    if not valid_chunk(path,y[start:end],2*a.k*c.n_dimers,a.k,times):
     tic=time.monotonic();x,raw,sampled=waveform_features(c,waves[start:end],t,observation,base);save_npz(path,X=x,raw=raw,y=y[start:end],times=sampled)
     if not valid_chunk(path,y[start:end],2*a.k*c.n_dimers,a.k,times):raise ValueError('Invalid generated chunk')
     with (a.output/'timing_events.jsonl').open('a') as log:log.write(json.dumps(dict(n_dimers=c.n_dimers,order=order,condition=ch,seed=c.seed,xi2=c.xi2,split=split,trials=end-start,seconds=time.monotonic()-tic))+'\n')
     print(f'{dest.name}: {split} {end}/{len(y)}',flush=True)
    with np.load(path,allow_pickle=False) as z:xx.append(z['X']);rr.append(z['raw'])
   arrays.update({f'X_{split}':np.concatenate(xx),f'raw_{split}':np.concatenate(rr),f'y_{split}':y,f'iq_{split}':np.column_stack([constellation(order)[y].real,constellation(order)[y].imag]),f'coherent_iq_{split}':coherent})
  z=constellation(order);arrays.update(constellation=np.column_stack([z.real,z.imag]),sample_times_s=times,carrier_frequency_hz=np.array(c.frequency),fingerprint=np.array(fingerprint),awgn_reference_power=np.array(power))
  save_npz(feature,**arrays);save_json(marker,dict(fingerprint=fingerprint,sha256=sha(feature),elapsed_seconds=time.monotonic()-begin));print('Complete:',dest,flush=True)
 print('Features complete. Run fit_gqc_qam_readout.py separately.',flush=True)
if __name__=='__main__':
 signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
 try:main()
 except KeyboardInterrupt:sys.exit(130)
