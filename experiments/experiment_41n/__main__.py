"""Run the calibrated, chronological 41N structural transfer experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
from time import monotonic
from traceback import format_exc

import numpy as np
import pandas as pd
import psutil

from experiments.experiment_41m import __main__ as prior
from experiments.experiment_41n import reporting as report
from src.stats import adaptive41n as s
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

ROOT=Path('results/experiment_41n_change_aware_structural_transfer')
CALIBRATION=tuple(range(370500,370524))
CONFIRMATION=(370530,370531,370532)
STAGES=('validation','smoke','calibration','structure','pilot','downstream','confirmation','report')


def configuration(out):
    source=s.j.g.A.native(prior.ROOT)
    if out==source.resolve() or source.resolve() in out.parents:
        raise ValueError('Choose a new 41N results directory outside 41M.')
    config,items=prior.configuration(out)
    saved=json.loads((source/'experiment_config.json').read_text())
    digest=s.j.g.A.configuration_digest(saved)
    status=json.loads((source/'terminal_status.json').read_text())
    if saved!=config or status!=dict(status='COMPLETED',stage='report',digest=digest):
        raise ValueError('41N requires the completed frozen 41M archive.')
    names=('experiment_config.json','terminal_status.json','terminal_recovery.csv','context_count_sensitivity.csv',
           'precision_budget_manifest.csv','structural_gate_results.csv','confirmation_gate_results.csv')
    paths=[source/n for n in names]
    paths.extend(source/'artifacts'/(f'{s.j.g.label(item)}_{scenario}_STRUCTURE.sha256.json')
                 for item in items for scenario in s.m.SCENARIOS)
    files=('experiments/experiment_41n/__main__.py','experiments/experiment_41n/__init__.py',
           'experiments/experiment_41n/reporting.py','src/stats/adaptive41n.py',
           'src/ssm/trajectory40_diagnostics.py','src/factorization/wilson_factorization.py')
    return dict(config,parent_m=digest,source_m=str(source),window_length=1000,step=1000,overlap_step=500,
                calibration_seeds=list(CALIBRATION),confirmation_seeds=list(CONFIRMATION),
                scenarios=list(s.SCENARIOS),sweep_budget=1500,
                code={**config['code'],**{name:s.j.g.A.file_hash(Path(name)) for name in files}},
                historical_hashes={**config['historical_hashes'],**{str(p):s.j.g.A.file_hash(p) for p in paths}}),items


def validate(root,config,items):
    source=Path(config['source_m'])
    rows,reproduction=[],[]
    baseline=pd.read_csv(source/'terminal_recovery.csv')
    for item in items:
        bundle=s.j.h.bundle(config,item)
        local=prior.local(config,item)
        for scenario in s.m.SCENARIOS:
            data=s.j.i41.required(source,config['parent_m'],f'{s.j.g.label(item)}_{scenario}_STRUCTURE')
            for row in data['rows']:
                if row['b']==20 and row['K_context']==5 and row['method'] in (
                        'LOCAL-MAG','LOCAL-UQ','CONTEXT-MAG-MEAN','POOLED-CONTEXT-MAG','RESERVE-C15-L5','RESERVE-C10-L10'):
                    reproduction.append(dict(row,source='Archived independent window 41M'))
            score=data['maps'][scenario,5,'LOCAL-MAG','BINARY']['map']
            np.testing.assert_array_equal(score,s.m.allocate(local['MAG'],20,'BINARY','audit')['map'])
        reference=prior.previous.baseline(config,item,'estimated','MAG-BINARY-B20-L300')[1]
        np.testing.assert_array_equal(s.m.allocate(local['MAG'],20,'BINARY','audit')['map'],reference['map'])
        for name in ('UNIFORM-600','MAG-BINARY-B20-L300','SHARED-POOLED-CONTEXT-MAG-K5-BINARY'):
            matched=baseline[(baseline.seed==item['seed'])&(baseline.rho==item['rho'])&(baseline.method==name)]
            assert len(matched)==1 and matched.termination.iloc[0]=='CONVERGED'
            reproduction.append(dict(matched.iloc[0].to_dict(),source='Archived converged 41M'))
        rows.append(dict(item,check='41M archived relevance, recovery, directed group map and exact budget',status='PASS'))
    stream=s.simulate(s.archive_model(config,items[0]),items[0],'N2-04',config['initializer'])
    changed=dict(stream,y=stream['y'].copy(),u=stream['u'].copy())
    changed['y'][6000:]+=100.
    changed['u'][6000:]-=50.
    a,b=(s.window(x,5000,6000) for x in (stream,changed))
    for field in ('y','u','input_prehistory'):
        np.testing.assert_array_equal(a['observed'][field],b['observed'][field])
    np.testing.assert_array_equal(a['phi'],b['phi'])
    p=s.m.context_initial(a,config)
    q=s.m.context_initial(b,config)
    np.testing.assert_array_equal(p['MAG'],q['MAG'])
    np.testing.assert_array_equal(p['UQ'],q['UQ'])
    spec_a=s.m.allocate(s.m.rank(p['MAG']),20,'BINARY','leakage')
    spec_b=s.m.allocate(s.m.rank(q['MAG']),20,'BINARY','leakage')
    np.testing.assert_array_equal(spec_a['map'],spec_b['map'])
    def innovations(trial,probe):
        o,param=trial['observed'],probe['param']
        return s.filter_predictions(o['y'],trial['phi']@param['Theta'].reshape(20,-1).T,
                                    param['A'],o['C'],param['Q'],o['R'],s.j.g.A.resource_guard)[2]
    np.testing.assert_array_equal(innovations(a,p),innovations(b,q))
    np.testing.assert_array_equal(p['param']['A'],q['param']['A'])
    for nw,tapers in ((2,3),(3,5),(4,7)):
        spec,diag=s.multitaper(a['observed']['y'],nw,tapers)
        np.testing.assert_allclose(s.contrast(spec,spec),0.,atol=1e-20)
        rows.append(dict(check='DPSS Parseval, Hermitian SPD and identical-spectrum zero discrepancy',status='PASS',**diag))
    rows.append(dict(check='Future observation perturbation leaves completed window features, scores and maps identical',status='PASS'))
    atomic_csv(rows,root/'numerical_validation.csv')
    atomic_csv(reproduction,root/'baseline_reproduction.csv')


def dispatch(root,name,fn,jobs,workers):
    if not jobs:
        return []
    rows=[]
    with ProcessPoolExecutor(max_workers=min(workers,len(jobs))) as pool:
        futures={pool.submit(fn,*args):index for index,args in enumerate(jobs)}
        for future in as_completed(futures):
            index=futures[future]
            try:
                result=future.result()
                rows.append(dict(index=index,status='COMPLETED',result=result))
            except Exception as error:
                rows.append(dict(index=index,status='FAILED',error=repr(error),traceback=format_exc()))
            atomic_csv([{k:v for k,v in r.items() if k!='result'} for r in rows],root/name/'run_manifest.csv')
            print(f'41N {name} {len(rows)}/{len(jobs)} complete',flush=True)
    if any(r['status']=='FAILED' for r in rows):
        raise RuntimeError(f'A 41N {name} task failed. See {name}/run_manifest.csv.')
    return [r['result'] for r in sorted(rows,key=lambda r:r['index'])]


def new_items(seeds):
    return [dict(seed=seed,rho=rho,kind='new',stage='confirmation') for seed in seeds for rho in (0.,.95)]


def calibration(root,digest,config,workers):
    archive=prior.previous.prior.parent.h40.legacy.network_inventory()
    used={seed for name,seeds in archive.items() if name!=root.name for seed in seeds}
    if used.intersection(CALIBRATION):
        raise ValueError('Calibration seeds overlap archived experiments.')
    inputs=[dict(seed=seed,rho=(0.,.95)[i%2],kind='new',stage='calibration') for i,seed in enumerate(CALIBRATION)]
    tasks=[(root,digest,config,item,'N0',None,i<6,False,True) for i,item in enumerate(inputs)]
    data=dispatch(root,'calibration',s.stream_task,tasks,workers)
    thresholds,rows=s.calibrate(list(zip(inputs,data)))
    atomic_json(thresholds,root/'detector_thresholds.json')
    atomic_csv(rows,root/'stationary_detector_calibration.csv')
    report.false_alarm_summary(rows,root/'stationary_detector_summary.csv')
    return thresholds


def structural_jobs(root,digest,config,items,thresholds,*,fresh=False):
    base=[(root,digest,config,item,scenario,thresholds,True,False,fresh)
          for item in items for scenario in (s.CORE if fresh else s.SCENARIOS[:8])
    ]
    if not fresh:
        pilot=[x for x in items if x['seed']==370121]
        base.extend((root,digest,config,item,scenario,thresholds,True,False,False)
                    for item in pilot for scenario in s.SCENARIOS[8:])
        base.extend((root,digest,config,item,'N2-04',thresholds,True,True,False) for item in pilot)
    return base


def load_structure(root,digest,task):
    _,_,_,item,scenario,_,_,overlap,*_=task
    label=f'{s.j.g.label(item)}_{scenario}'+('_OVERLAP' if overlap else '')
    return s.j.i41.required(root,digest,label+'_STRUCTURE')


def recovery_jobs(root,digest,config,tasks,selected,pilot=False):
    seen=set()
    out=[]
    fixed_forgetting=json.loads((root/'fixed_forgetting_selection.json').read_text())['selected']
    for task in tasks:
        _,_,_,item,scenario,_,_,overlap,*_=task
        if scenario not in s.CORE or pilot and item['seed']!=370121 or overlap and not pilot:
            continue
        record=load_structure(root,digest,task)
        methods={'LOCAL-MAG','CONTEXT-FIXED-K5','RESERVE-C10-L10',fixed_forgetting,*selected}
        checkpoints=(5500,) if overlap else (5000,6000,8000,11000)
        for stop in checkpoints:
            if (item['seed'],item['rho'],scenario,stop) in seen:
                continue
            seen.add((item['seed'],item['rho'],scenario,stop))
            for name in sorted(methods|({'ORACLE-TARGET-B20'} if pilot and stop==6000 else set())):
                if (stop,name) in record['maps']:
                    out.append((root,digest,config,item,scenario,stop,record['maps'][stop,name],overlap))
            for cross in (300,600):
                spec=s.k.registered_spec(f'UNIFORM-{cross}',s.j.uniform(20,cross),'uniform',300)
                out.append((root,digest,config,item,scenario,stop,spec,overlap))
            for name in selected:
                if (stop,name) not in record['maps']:
                    continue
                spec=record['maps'][stop,name]
                shuffle=list(s.j.controls_for(spec,[411905,item['seed'],stop],1))[1]
                for name2,array,family in ((f'MEAN-{name}',s.j.uniform(20,600-6000/380),'mean'),
                                          (shuffle['method'],shuffle['map'],'shuffle')):
                    guard=s.k.registered_spec(name2,array,family,300,budget=20,reference=name)
                    out.append((root,digest,config,item,scenario,stop,guard,overlap))
    return out


def fit_dispatch(root,stage,tasks,workers):
    def identity(task):
        _,_,_,item,scenario,stop,spec,_=task
        return item['seed'],item['rho'],scenario,stop,spec['precision_sha256']
    unique={}
    for task in tasks:
        unique.setdefault(identity(task),task)
    atomic_csv([dict(task[3],scenario=task[4],window_end=task[5],method=task[6]['method'],
                     precision_sha256=task[6]['precision_sha256']) for task in tasks],
               root/stage/'task_manifest.csv')
    computed=dispatch(root,stage,s.fit_window,list(unique.values()),workers)
    indexed=dict(zip(unique,computed))
    return [dict(record,meta=dict(record['meta'],method=task[6]['method']),
                 terminal=dict(record['terminal'],method=task[6]['method']))
            for task in tasks for record in [indexed[identity(task)]]]


def run(root,digest,config,items,workers,name):
    if name=='validation':
        validate(root,config,items)
        return
    if name=='calibration':
        calibration(root,digest,config,workers)
        return
    if name=='smoke':
        smoke(root,digest,config,items[0])
        return
    thresholds=json.loads((root/'detector_thresholds.json').read_text())
    if name=='structure':
        jobs=structural_jobs(root,digest,config,items,thresholds)
        dispatch(root,name,s.stream_task,jobs,workers)
        report.structure(root,[load_structure(root,digest,job) for job in jobs])
    elif name in ('pilot','downstream'):
        selected=json.loads((root/'structural_selection.json').read_text())
        if not selected:
            return
        jobs=recovery_jobs(root,digest,config,structural_jobs(root,digest,config,items,thresholds),selected,pilot=name=='pilot')
        results=fit_dispatch(root,name,jobs,workers)
        report.downstream(root,digest,results,selected,pilot=name=='pilot')
        if name=='pilot':
            unique={row['artifact'] for row in results}
            total=sum(s.j.i41.required(root,digest,artifact)['runtime'][0]['seconds'] for artifact in unique)
            development=recovery_jobs(root,digest,config,structural_jobs(root,digest,config,items,thresholds),selected)
            fit_count=len({(row[3]['seed'],row[3]['rho'],row[4],row[5],row[6]['precision_sha256']) for row in development})
            atomic_json(dict(pilot_unique_fits=len(unique),pilot_sweep_seconds=total,
                             development_unique_fits=fit_count,
                             development_wall_hours_estimate=total*fit_count/len(unique)/workers/3600),
                        root/'pilot_runtime_estimate.json')
    elif name=='confirmation':
        path=root/'confirmation_selection.json'
        if not path.is_file() or not json.loads(path.read_text()):
            return
        controls=prior.previous.prior.parent.h40.legacy.network_inventory()
        used={seed for experiment,seeds in controls.items() if experiment!=root.name for seed in seeds}
        if used.intersection(CONFIRMATION):
            raise ValueError('Confirmation seeds overlap archived experiments.')
        selected=json.loads(path.read_text())
        independent=new_items(CONFIRMATION)
        jobs=structural_jobs(root,digest,config,independent,thresholds,fresh=True)
        dispatch(root,'confirmation_structure',s.stream_task,jobs,workers)
        results=fit_dispatch(root,name,recovery_jobs(root,digest,config,jobs,selected),workers)
        report.downstream(root,digest,results,selected,confirmation=True)
    elif name=='report':
        report.finish(root)
        manifests=[pd.read_csv(p).assign(stage=p.parent.name) for p in root.rglob('run_manifest.csv')
                   if p.parent!=root and root/'smoke' not in p.parents]
        if manifests:
            atomic_csv(pd.concat(manifests,ignore_index=True),root/'run_manifest.csv')
        after={name:s.j.g.A.file_hash(Path(name)) for name in config['historical_hashes']}
        atomic_json(dict(unchanged=after==config['historical_hashes'],checked=len(after)),root/'historical_noninterference.json')
        if after!=config['historical_hashes']:
            raise ValueError('Historical inputs changed during 41N.')


def smoke(root,digest,config,item):
    stream=s.simulate(s.archive_model(config,item),item,'N2-04',config['initializer'])
    thresholds=[dict(lower=-.4,upper=.4,strong=.7) for _ in range(4)]
    local=np.linspace(1,0,380)
    old=local[::-1]
    cold=(np.zeros(380,dtype=int),np.zeros(380,dtype=int))
    first=s.practical_step(local,old,cold,thresholds,False,'EDGE-ADAPT-RESERVE')
    assert not first['birth'].any() and not first['obsolete'].any()
    second=s.practical_step(local,old,first['counts'],thresholds,False,'EDGE-ADAPT-RESERVE')
    spec=s.m.allocate(second['score'],20,'BINARY','smoke')
    assert second['birth'].any() and spec['D']==6000
    assert stream['meta']['incoming']==4 and stream['meta']['maximum_radius']<1
    atomic_csv([dict(status='PASS',checks='continuous simulation, two disjoint confirmations, exact binary budget')],
               root/'smoke'/'smoke_results.csv')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    parser.add_argument('--through-stage',choices=STAGES,default='report')
    args=parser.parse_args()
    if args.workers<1:
        parser.error('--workers must be positive.')
    config,items=configuration(args.results_dir.resolve())
    digest=s.j.g.A.configuration_digest(config)
    root=s.j.g.A.native(args.results_dir)
    root.mkdir(parents=True,exist_ok=True)
    workers=min(args.workers,psutil.cpu_count(logical=False) or 1,max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.5)))
    stages=STAGES[:STAGES.index(args.through_stage)+1]
    if args.through_stage!='smoke':
        stages=tuple(x for x in stages if x!='smoke')
    with exclusive_run(root/'_RUNNING.lock'):
        manifest=root/'experiment_config.json'
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text())!=config:
                parser.error('Resume requires --resume and the frozen 41N configuration.')
        else:
            atomic_json(config,manifest)
        atomic_json(config['code'],root/'implementation_manifest.json')
        atomic_json(config['historical_hashes'],root/'historical_input_hashes.json')
        atomic_json(dict(workers=workers,inner_threads=1,available_disk_GiB=shutil.disk_usage(root).free/2**30,
                         structural_streams=58,spectral_calibration_streams=24,posterior_calibration_streams=6),
                    root/'resource_plan.json')
        try:
            for stage in stages:
                marker=root/stage/'_COMPLETED.json'
                if marker.exists():
                    if json.loads(marker.read_text())['digest']!=digest:
                        raise ValueError(f'Frozen stage digest mismatch for {stage}.')
                    continue
                atomic_json(dict(status='RUNNING',stage=stage,digest=digest),root/'terminal_status.json')
                began=monotonic()
                run(root,digest,config,items,workers,stage)
                atomic_json(dict(digest=digest,seconds=monotonic()-began),marker)
            atomic_json(dict(status='COMPLETED',stage=args.through_stage,digest=digest),root/'terminal_status.json')
        except BaseException as exc:
            atomic_json(dict(status='FAILED',stage=stage,digest=digest,error=repr(exc),traceback=format_exc()),
                        root/'terminal_status.json')
            raise


if __name__=='__main__':
    main()
