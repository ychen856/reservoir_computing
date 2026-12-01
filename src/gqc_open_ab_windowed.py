"""Shared implementation for separate integral and Fourier open A/B runs."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sys

import numpy as np

WINDOWS = [4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 132, 136, 144, 160, 192]
RIDGES = [1e-8, 1e-6, 1e-4, .01, 1., 100.]
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    os.replace(temp, path)


def save_npz(path, **arrays):
    temp = path.with_suffix('.npz.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temp, path)


def valid(path, marker):
    try:
        info = json.loads(marker.read_text())
        return info if info['sha256'] == sha(path) else None
    except (OSError, ValueError, KeyError):
        return None


def save_csv(path, rows):
    import csv
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def plot_results(rows, task, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if task == 'integral':
        encodings = list(dict.fromkeys(r['encoding'] for r in rows))
        fig, axes = plt.subplots(len(encodings), 2, figsize=(10, 3.5*len(encodings)), squeeze=False)
        panels = [(axes[i, j], encoding, f'integral_order{j+1}', 'test_nrmse')
                  for i, encoding in enumerate(encodings) for j in range(2)]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), squeeze=False)
        panels = [(axes[0, 0], 'amplitude', 'fourier', 'test_complex_nrmse'),
                  (axes[0, 1], 'amplitude', 'fourier', 'test_worst_bin_nrmse')]
    for ax, encoding, name, metric in panels:
        for count in sorted({r['n_dimers'] for r in rows}):
            subset = [r for r in rows if r['n_dimers']==count and r['encoding']==encoding and r['task']==name]
            by_window = {}
            for row in subset:
                by_window.setdefault(row['window'], []).append(row[metric])
            windows = sorted(by_window)
            means = [np.mean(by_window[w]) for w in windows]
            label = '1 dimer (A only)' if count == 1 else f'{count} dimers (A/B)'
            ax.plot(windows, means, marker='o', markersize=3, label=label)
        ax.axhline(.1, color='black', linestyle='--', linewidth=1)
        ax.set_yscale('log')
        ax.set_xlabel('Window length (symbols)')
        ax.set_ylabel('Worst-bin complex NRMSE' if metric=='test_worst_bin_nrmse' else
                      'Complex NRMSE' if name=='fourier' else 'NRMSE')
        ax.set_title(f'{encoding}, {name.replace("_", " ")}')
        ax.grid(True, alpha=.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output/'curves.png', dpi=220)
    fig.savefig(output/'curves.pdf')
    plt.close(fig)


def main(task):
    from src.pass_gqc.common import parser, load_cases, validate
    from src.pass_gqc.windowed import modulation_values, rf_features, targets, fit_predict, sliding_dft, complex_nrmse
    p = parser('benchmarks', (task,))
    p.set_defaults(design_indices=[5], modes=['graphene'], seeds=[44], xi2=[.5, 2.],
                   routing='interleaved', ordering='age', cycles_per_symbol=1., amplitude=1e-4,
                   washout=200, symbols=3000, n_dimers=1, k=8, points_per_symbol=16, train_ratio=.6, ridge=1e-6, output=Path('results/pass_gqc/open_ab_windowed'))
    p.add_argument('--counts', type=int, nargs='+', default=[1, 4, 8, 16, 32], help='TOTAL dimers across A and B')
    p.add_argument('--windows', type=int, nargs='+', default=WINDOWS)
    p.add_argument('--split-gap', type=int, default=192, help='Fixed split across tasks and window lists')
    p.add_argument('--encodings', nargs='+', choices=['amplitude','phase'], default=['amplitude','phase'] if task=='integral' else ['amplitude'])
    p.add_argument('--levels', type=int, default=8)
    p.add_argument('--ridges', type=float, nargs='+', default=RIDGES)
    p.add_argument('--plan', action='store_true')
    a = p.parse_args()
    validate(a)
    if (len(a.design_indices)!=1 or a.design_indices[0] not in (5,37) or a.modes!=['graphene']
            or a.tasks != [task] or len(a.xi2)!=2 or a.xi2[0]==a.xi2[1]
            or any(n!=1 and (n<2 or n%2) for n in a.counts)
            or min(a.windows)<2 or a.split_gap<max(a.windows) or min(a.seeds)<0
            or a.levels<2 or not np.isfinite(a.ridges).all() or min(a.ridges)<=0
            or a.routing!='interleaved' or a.ordering!='age'
            or getattr(a,'coupling_l_nh',None) is not None):
        p.error('Require one Design 5/37, open graphene, two distinct xi2 values, positive even totals (or 1), positive ridges, gap>=max(window)')
    if task=='fourier' and a.encodings!=['amplitude']:
        p.error('Fourier uses amplitude encoding')
    design = a.design_indices[0]
    root = a.output.resolve()/f'design_{design}'
    output = root/task
    for path in (root, output):
        if not a.plan:
            path.mkdir(parents=True, exist_ok=True)
    source_paths = sorted({*ROOT.joinpath('src/pass_gqc').glob('*.py'), *ROOT.joinpath('src/circuits').glob('*.py'),
                           Path(__file__)})
    source_hash = {str(path.relative_to(ROOT)):sha(path) for path in source_paths}
    base_config = dict(design_index=design, mode='graphene', topology='open', xi2_A=a.xi2[0], xi2_B=a.xi2[1],
                       symbols=a.symbols, washout=a.washout, split_gap=a.split_gap, k=a.k,
                       points_per_symbol=a.points_per_symbol, cycles_per_symbol=a.cycles_per_symbol,
                       amplitude=a.amplitude, levels=a.levels, ep_table_sha256=sha(a.ep_table),
                       source_sha256=source_hash, protocol='two independent round-robin banks; full input to each bank; linear readout')
    jobs=[]
    for seed in dict.fromkeys(a.seeds):
        a.seeds=[seed]
        for count in dict.fromkeys(a.counts):
            a.n_dimers=1 if count==1 else count//2
            cases={case.xi2:case for case in load_cases(a)}
            jobs.append((count,cases[a.xi2[0]],cases[a.xi2[1]]))
    if a.plan:
        for count, bank_a, _ in jobs:
            print(f'Design {design}: {task}, total={count}, A={1 if count==1 else count//2}, B={0 if count==1 else count//2}, seed={bank_a.seed}, windows={a.windows}')
        return
    # Shared lock avoids two tasks duplicating writes to the common bank cache.
    with (root/'.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f'Another task uses {root}. Run integral and Fourier sequentially for this design.')
        rows=[]
        for count, bank_a, bank_b in jobs:
            gap=a.split_gap
            start=max(gap,a.washout)
            train=slice(start,start+int(.6*a.symbols))
            val=slice(train.stop+gap,train.stop+gap+int(.2*a.symbols))
            test=slice(val.stop+gap,start+a.symbols+2*gap)
            if min(train.stop-train.start,val.stop-val.start,test.stop-test.start)<3:
                raise ValueError('Too few split samples')
            stimulus=np.random.default_rng(bank_a.seed).uniform(-1,1,test.stop)
            ts=a.cycles_per_symbol/bank_a.frequency
            for encoding in dict.fromkeys(a.encodings):
                config=dict(base_config, n_dimers=count, seed=bank_a.seed, encoding=encoding,
                            carrier_hz=bank_a.frequency, symbol_period_s=ts,
                            splits={k:[s.start,s.stop] for k,s in [('train',train),('validation',val),('test',test)]})
                run_dir=output/f'{count}dimers'/f'seed_{bank_a.seed}'/encoding
                run_dir.mkdir(parents=True,exist_ok=True)
                meta=run_dir/'config.json'
                evaluation_config=dict(config,ridges=a.ridges)
                if meta.exists() and json.loads(meta.read_text())!=evaluation_config:
                    raise ValueError(f'Changed configuration/source at {run_dir}; choose another --output')
                save_json(meta,evaluation_config)
                values,phases,current=modulation_values(stimulus,encoding,a.levels,'continuous',a.amplitude,.8)
                cache_key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:20]
                cache_dir=root/'feature_cache'/cache_key
                cache_dir.mkdir(parents=True,exist_ok=True)
                banks=[]
                for label,case in [('A',bank_a)]+([] if count==1 else [('B',bank_b)]):
                    path=cache_dir/f'bank_{label}.npz';marker=cache_dir/f'bank_{label}.json'
                    if not valid(path,marker):
                        print(f'Design {design} {count} dimers {encoding}: simulate bank {label}',flush=True)
                        X,_=rf_features(case,phases,current,ts,a.k,a.points_per_symbol)
                        if X.shape!=(len(values),2*a.k*case.n_dimers) or not np.isfinite(X).all():
                            raise ValueError('Invalid bank features')
                        save_npz(path,X=X)
                        save_json(marker,dict(sha256=sha(path)))
                    with np.load(path,allow_pickle=False) as saved:
                        banks.append(saved['X'])
                # Match the existing dual pilot's feature ordering exactly.
                features=banks[0] if count==1 else np.stack(banks,axis=2).reshape(len(values),-1)
                for window in dict.fromkeys(a.windows):
                    path=run_dir/f'L{window}.npz';marker=run_dir/f'L{window}.json'
                    info=valid(path,marker)
                    if info:
                        rows.extend(info['rows']);continue
                    print(f'Design {design}: {task} {count} dimers, {encoding}, L={window}',flush=True)
                    base=dict(design_index=design,n_dimers=count,bank_A=1 if count==1 else count//2,
                              bank_B=0 if count==1 else count//2,configuration='A_only' if count==1 else 'AB',
                              xi2_A=a.xi2[0],xi2_B=a.xi2[1],seed=bank_a.seed,encoding=encoding,
                              window=window,window_seconds=window*ts,features=features.shape[1],readout='linear')
                    if task=='integral':
                        target=targets(values,window,ts)
                        pred,ridge,metrics,model=fit_predict(features,target,train,val,test,a.ridges)
                        detail=[dict(base,task=f'integral_order{i+1}',ridge=ridge,
                                     validation_nmse=metrics['validation_nmse'][i],test_nmse=metrics['test_nmse'][i],
                                     test_nrmse=float(np.sqrt(metrics['test_nmse'][i]))) for i in (0,1)]
                        save_npz(path,target=target[test],prediction=pred[test],symbol_index=np.arange(test.start,test.stop),**model)
                    else:
                        spectrum=sliding_dft(values,window)
                        imaginary=slice(1,-1 if window%2==0 else None)
                        target=np.column_stack((spectrum.real,spectrum[:,imaginary].imag))
                        fitted,ridge,_,model=fit_predict(features,target,train,val,test,a.ridges)
                        width=spectrum.shape[1]
                        pred=fitted[:,:width].astype(complex)
                        pred[:,imaginary]+=1j*fitted[:,width:]
                        _,validation=complex_nrmse(spectrum[val],pred[val],window)
                        per_bin,error=complex_nrmse(spectrum[test],pred[test],window)
                        detail=[dict(base,task='fourier',ridge=ridge,validation_complex_nrmse=validation,
                                     test_complex_nrmse=error,test_worst_bin_nrmse=float(np.max(per_bin)))]
                        save_npz(path,target=spectrum[test],prediction=pred[test],per_bin_nrmse=per_bin,
                                 frequency_hz=np.fft.rfftfreq(window,d=ts),symbol_index=np.arange(test.start,test.stop),**model)
                    if not all(np.isfinite(v) for r in detail for k,v in r.items() if k.startswith(('test_','validation_'))):
                        raise ValueError(f'Nonfinite error at {path}')
                    save_json(marker,dict(sha256=sha(path),rows=detail))
                    rows.extend(detail)
                    save_csv(output/'summary.csv',rows)
        save_csv(output/'summary.csv',rows)
        plot_results(rows,task,output)
        print(f'Complete: {output}',flush=True)


def entry(task):
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    try:
        main(task)
    except KeyboardInterrupt:
        print('Interrupted; completed banks and windows are retained.',file=sys.stderr)
        sys.exit(130)
