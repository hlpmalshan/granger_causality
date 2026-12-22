"""Run the registered 41K support-error and precision-budget grids."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from multiprocessing import Manager
from pathlib import Path
from queue import Empty
import shutil
import sys
from time import monotonic
from traceback import format_exc

import numpy as np
import pandas as pd
import psutil

from experiments.experiment_41j import __main__ as parent
from experiments.experiment_41k import reporting
from src.stats import budgeted41k as s
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

ROOT=Path('results/experiment_41k_sparsity_budgeted_regularization')
STAGES=('validation','smoke','pilot','fixed','corruption','targeted','budgeted','controls','confirmation','report')
SEEDS=(370194,370195,370196)


def configuration(root):
    ancestors=(parent.h40.ROOT,s.SOURCE,s.j.SOURCE,s.j.h.SOURCE,s.j.i41.ARCHIVE,s.j.g.A.ROOT)
    if any(root==p.resolve() or p.resolve() in root.parents for p in ancestors):
        raise ValueError('41K requires a results directory outside the historical archives.')
    old,items=parent.configuration(s.SOURCE.resolve().parent/'unused_41k_config')
    frozen=json.loads((s.SOURCE/'experiment_config.json').read_text(encoding='utf8'))
    if old!=frozen:
        raise ValueError('Current 41J code or inputs differ from its completed configuration.')
    digest=s.j.g.A.configuration_digest(frozen)
    status=json.loads((s.SOURCE/'terminal_status.json').read_text())
    if (status['status'],status['stage'],status['digest'])!=('COMPLETED','report',digest):
        raise ValueError('A completed 41J report is required.')
    files=['experiment_config.json','terminal_status.json','dataset_manifest.csv','terminal_recovery.csv',
           'runtime_convergence.csv','decision_summary.csv','scientific_report.md','numerical_validation.csv']
    sources=[s.SOURCE/name for name in files]
    for item in items:
        for nuisance in ('estimated','true'):
            prefix=s.j.tag(item,nuisance)
            sources.append(s.SOURCE/'artifacts'/(prefix+'_SCORES.sha256.json'))
            for method in s.REGISTERED:
                path=s.SOURCE/'artifacts'/(prefix+'_'+method+'_DONE.sha256.json')
                if path.is_file():
                    sources.append(path)
    files=('src/stats/budgeted41k.py','experiments/experiment_41k/__main__.py',
           'experiments/experiment_41k/reporting.py','experiments/experiment_41k/__init__.py')
    config=dict(old,parent_j=digest,trial_seed=411020,confirmation_seeds=list(SEEDS),
                code={**old['code'],**{p:s.j.g.A.file_hash(Path(p)) for p in files}},
                historical_hashes={**old['historical_hashes'],**{str(p):s.j.g.A.file_hash(p) for p in sources}})
    return config,items


def construct(config,item,nuisance):
    data=s.j.h.bundle(config,item)
    arrays={name:values[4] for name,values in s.saved_scores(config,item,nuisance).items()}
    uniform=s.historical(config,item,nuisance,'UNIFORM-600')['spec']
    model=s.j.Fit(config,data,nuisance,uniform)
    initial=s.j.g.joint(model.initial()['posts'])
    oracle=s.oracle_maps(data,item['seed'],nuisance,arrays,initial)
    if nuisance=='estimated':
        practical,infeasible=s.practical_maps(arrays)
    else:
        score=arrays['MAG']
        practical=[s.registered_spec('MAG-BINARY-B20-L300',s.allocation(score,20,300,'BINARY'),
                                     'budgeted',300,budget=20,fit=True,score='MAG',architecture='BINARY')]
        for spec in oracle:
            spec['fit']=spec['method']=='CORRUPT-11-R1-L300'
        infeasible=[]
    controls=s.control_maps(oracle+practical,item) if nuisance=='estimated' else []
    refs=[*(f'UNIFORM-{cross}' for cross in s.j.UNIFORMS),'ORACLE-300-600','ORACLE-100-600']
    refs.extend(name for name in s.REGISTERED if not name.startswith('ORACLE') and (
                s.SOURCE/'artifacts'/(s.j.tag(item,nuisance)+'_'+name+'_DONE.pkl')).is_file())
    archived=[s.historical(config,item,nuisance,name)['spec'] for name in refs]
    return dict(item=item,nuisance=nuisance,maps=oracle+practical+controls,archives=archived,
                scores=arrays,infeasible=infeasible)


def jobs_for(plans,families,budget):
    return [(plan['item'],plan['nuisance'],spec,budget) for plan in plans for spec in plan['maps']
            if spec['fit'] and spec['family'] in families]


def freeze_tasks(jobs):
    rows=[]
    for item,nuisance,spec,budget in jobs:
        rows.append(dict(item,nuisance=nuisance,method=spec['method'],precision_sha256=spec['precision_sha256'],
                         artifact=s.run_key(item,nuisance,spec)+'_DONE',maximum_sweeps=budget))
    return rows


def dispatch(root,digest,config,stage,jobs,workers,*,destination=None):
    folder=destination if destination is not None else root/stage
    manifest=folder/'task_manifest.json'
    frozen=freeze_tasks(jobs)
    if manifest.exists():
        if json.loads(manifest.read_text())!=frozen:
            raise ValueError(f'Frozen task manifest changed in {stage}')
    else:
        atomic_json(frozen,manifest)
    unique={}
    for item,nuisance,spec,budget in jobs:
        key=s.run_key(item,nuisance,spec)
        unique.setdefault(key,(item,nuisance,spec,budget))
    if not unique:
        return
    tasks=iter(unique.values())
    rows,active,running=[],{},{}
    began=monotonic()
    workers=min(workers,len(unique))
    with Manager() as manager, ProcessPoolExecutor(max_workers=workers) as pool:
        queue=manager.Queue()
        def submit():
            task=next(tasks,None)
            if task:
                running[pool.submit(s.execute,root,digest,config,task,queue)]=task
        for _ in range(workers):
            submit()
        try:
            while running:
                while True:
                    try:
                        pid,name,state=queue.get_nowait()
                    except Empty:
                        break
                    if name is None:
                        active.pop(pid,None)
                    else:
                        active[pid]=f'{name} {state}'
                message=f'41K {stage} {len(rows)}/{len(unique)} | active workers {len(active)}/{workers} | {monotonic()-began:.0f}s | '
                print('\r'+(message+', '.join(active.values()))[:155].ljust(155),end='',file=sys.stderr,flush=True)
                done,_=wait(running,timeout=2,return_when=FIRST_COMPLETED)
                for future in done:
                    item,nuisance,spec,_=running.pop(future)
                    try:
                        rows.append(future.result())
                    except Exception as exc:
                        rows.append(dict(item,nuisance=nuisance,method=spec['method'],status='FAILED',
                                         error=repr(exc),traceback=format_exc()))
                    atomic_csv(rows,folder/'run_manifest.csv')
                    submit()
        finally:
            print(f'\r41K {stage} {len(rows)}/{len(unique)} | active workers 0/{workers}'.ljust(155),file=sys.stderr)
    failed=sum(row['status']=='FAILED' for row in rows)
    if failed:
        raise RuntimeError(f'{stage}: {failed} failed work units. Check {folder}/run_manifest.csv')


def validate(root,config,items,workers):
    tests=[('UNIFORM-600',),('ORACLE-300-600','ORACLE-100-600'),('MAG-100-600','REPRO-300-600')]
    data_rows=[]
    for item in items:
        data=s.j.h.bundle(config,item)
        assert int(data['truth']['mask'][s.off_diagonal(20)].sum())==19
        for trial in (data['trials'][0],data['trials'][6]):
            for key in ('x','y','u','input_prehistory'):
                np.testing.assert_equal(s.j.array_hash(trial['data'][key]),trial['manifest'][key+'_sha256'])
            data_rows.append(dict(item,**{k:v for k,v in trial['manifest'].items() if k not in item},
                                  active_cross_edges=19))
    atomic_csv(data_rows,root/'dataset_manifest.csv')
    with ProcessPoolExecutor(max_workers=min(workers,3)) as pool:
        futures=[pool.submit(s.validate_run,config,items[i%2],'estimated',arms) for i,arms in enumerate(tests)]
        rows=[row for future in futures for row in future.result()]
    rows.extend(s.verify_scores(config,item,nuisance,s.j.h.bundle(config,item)) for item in items
                for nuisance in ('estimated','true'))
    atomic_csv(rows,root/'numerical_validation.csv')
    atomic_csv(s.validate_allocations(),root/'budget_allocation_validation.csv')


def acquire_plan(root,digest,config,items):
    return [unit(root,digest,s.j.tag(item,nuisance)+'_PLAN',lambda:construct(config,item,nuisance))
            for item in items for nuisance in (('estimated','true') if item['seed']==370121 else ('estimated',))]


def plan_resources(root,config,plans,workers):
    fits=[(p['item'],p['nuisance'],spec) for p in plans for spec in p['maps'] if spec['fit']]
    unique=len({s.run_key(*fit) for fit in fits})
    old=pd.read_csv(s.SOURCE/'runtime_convergence.csv').query("termination == 'CONVERGED' and newly_computed_sweeps > 0")
    median_sweeps=float(old.newly_computed_sweeps.median())
    median_time=float(old.average_sweep_seconds.median())
    atomic_json(dict(registered_branches=len(fits),unique_new_maps=unique,archived_references=sum(len(x['archives']) for x in plans),
                     median_historical_sweeps=median_sweeps,median_historical_seconds_per_sweep=median_time,
                     total_sweeps_estimate=unique*median_sweeps,wall_hours_estimate=unique*median_sweeps*median_time/workers/3600,
                     workers=workers,inner_threads=1,free_disk_GiB=shutil.disk_usage(root).free/2**30,
                     free_RAM_GiB=psutil.virtual_memory().available/2**30,checkpoint_policy='one atomic restart state per map'),
                root/'resource_plan.json')


def load_cases(root,digest,config,plans,completed):
    for plan in plans:
        item,nuisance=plan['item'],plan['nuisance']
        output={}
        for spec in plan['archives']:
            output[spec['method']]=s.historical(config,item,nuisance,spec['method'])
        for spec in plan['maps']:
            if not spec['fit'] or spec['family'] not in completed:
                continue
            key=s.run_key(item,nuisance,spec)
            output[spec['method']]=s.j.i41.required(root,digest,key+'_DONE')
        yield plan,output


def analytical_stage(root,digest,config,plans,with_fits):
    cases=load_cases(root,digest,config,plans,
                     {'corruption','drop','add','coherence','budgeted','mean','row_mean','shuffle'} if with_fits else set())
    rows=[]
    for plan,results in cases:
        item,nuisance=plan['item'],plan['nuisance']
        data=s.j.h.bundle(config,item)
        name=s.j.tag(item,nuisance)+('_MATCHED' if with_fits else '_FIXED')
        archive=unit(root,digest,name,lambda:s.matched_diagnostics(root,digest,config,item,nuisance,data,
                            plan['archives']+plan['maps'],results) if not with_fits else matched_window(config,plan,data,results))
        rows.append(archive)
        print(f'41K {"matched" if with_fits else "fixed"} diagnostics {len(rows)}/{len(plans)}',flush=True)
    return rows


def matched_window(config,plan,data,results):
    rows=[]
    specs={spec['method']:spec for spec in plan['archives']+plan['maps']}
    for name,case in results.items():
        spec=specs[name]
        if spec['family'] in ('mean','shuffle','row_mean','coherence'):
            continue
        model=s.j.Fit(config,data,plan['nuisance'],spec)
        window=case['window_moments']
        np.testing.assert_equal(window['N_eff'],995)
        mean,_,_=s.j.vb.update({'stats':window},model.b,model.q,model.prior)
        rows.append(dict(plan['item'],nuisance=plan['nuisance'],**s.spec_metadata(spec),
                         inference='Latent common window',transitions=995,termination=case['recovery'][0]['termination'],
                         **model.recovery(mean)))
    return dict(known=rows)


def stage(root,digest,config,items,plans,name,workers,defer):
    pilot=[p for p in plans if p['item']['seed']==370121 and p['nuisance']=='estimated']
    if name=='pilot':
        arms={'CORRUPT-11-R1-L300','MAG-BINARY-B20-L300'}
        tasks=[(p['item'],p['nuisance'],spec,config['budget']) for p in pilot for spec in p['maps'] if spec['method'] in arms]
        dispatch(root,digest,config,name,tasks,workers)
    elif name=='fixed':
        analytical_stage(root,digest,config,plans,False)
    elif name in ('corruption','targeted','budgeted','controls'):
        families={'corruption':('corruption',),'targeted':('drop','add','coherence'),'budgeted':('budgeted',),
                  'controls':('mean','shuffle','row_mean')}[name]
        dispatch(root,digest,config,name,jobs_for(plans,families,config['budget']),workers)
        if name=='controls':
            extra=unit(root,digest,'EXTRA_SHUFFLE_PLAN')
            if extra is None:
                extra=replay_extra(root,digest,plans,extra_shuffles(root,digest,config,plans))
            dispatch(root,digest,config,'controls/qualifying-shuffles',extra,workers)
            analytical_stage(root,digest,config,plans,True)
    elif name=='confirmation':
        table=reporting.terminal_table(load_cases(root,digest,config,plans,reporting.FITTED))
        decision=reporting.select(table)
        freeze=root/'confirmation'/'selection_freeze.json'
        if freeze.exists() and json.loads(freeze.read_text())!=decision:
            raise ValueError('The independent confirmation selection changed.')
        atomic_json(decision,freeze)
        if decision['selected'] and not defer:
            confirmation(root,digest,config,items,decision['selected'],workers)
    elif name=='report':
        reporting.write(root,digest,config,plans,load_cases(root,digest,config,plans,reporting.FITTED),defer)
        after={name:s.j.g.A.file_hash(Path(name)) for name in config['historical_hashes']}
        atomic_json(dict(unchanged=after==config['historical_hashes'],checked=len(after)),root/'historical_noninterference.json')
        if after!=config['historical_hashes']:
            raise ValueError('A historical input changed during 41K.')


def extra_shuffles(root,digest,config,plans):
    table=reporting.terminal_table(load_cases(root,digest,config,plans,reporting.FITTED))
    possible=reporting.select(table,require_controls=False)['selected']
    jobs=[]
    for plan in plans:
        if plan['nuisance']!='estimated':
            continue
        for spec in tuple(plan['maps']):
            if spec['method'] not in possible or any(x['family']=='shuffle' and x['reference']==spec['method'] for x in plan['maps']):
                continue
            seed=[411004,plan['item']['seed'],round(plan['item']['rho']*100),possible.index(spec['method'])]
            shuffle=list(s.j.controls_for(spec,seed,3 if plan['item']['seed']==370121 else 1))[1:]
            for ctrl in shuffle:
                ctrl=s.registered_spec(ctrl['method'],ctrl['map'],'shuffle',spec['low'],budget=round(spec['b']),
                                       fit=True,reference=spec['method'],shuffle_seed=ctrl['shuffle_seed'])
                jobs.append((plan['item'],plan['nuisance'],ctrl,config['budget']))
    return jobs


def replay_extra(root,digest,plans,jobs):
    ext=unit(root,digest,'EXTRA_SHUFFLE_PLAN',lambda:jobs)
    for p in plans:
        p['maps'].extend(spec for item,nuisance,spec,_ in ext if (item,nuisance)==(p['item'],p['nuisance']))
    return ext


def confirmation(root,digest,config,items,selected,workers):
    known={seed for experiment,group in parent.h40.legacy.network_inventory().items()
           if experiment!=root.name for seed in group}
    if known.intersection(SEEDS):
        raise ValueError('A registered confirmation seed is already in historical use.')
    jobs,all_uniform=[],[]
    new=[dict(seed=seed,rho=rho,stage='confirmation',kind='new') for seed in SEEDS for rho in (0.,.95)]
    hashes={}
    manifests=[]
    for item in new:
        generated=unit(root,digest,s.j.g.label(item)+'_DATA',
                       lambda:parent.data_for_confirmation(root,digest,config,items,item))
        fingerprint=s.j.array_hash(generated['truth']['A'])
        if item['seed'] in hashes and hashes[item['seed']]!=fingerprint:
            raise ValueError('Confirmation dynamics differ across the matched stimulus conditions.')
        hashes[item['seed']]=fingerprint
        manifests.extend(trial['manifest'] for trial in (generated['trials'][0],generated['trials'][6]))
        all_uniform.extend((item,'estimated',s.registered_spec(f'UNIFORM-{cross}',s.j.uniform(20,cross),'uniform',
                                                               min(cross,300)),config['budget'])
                           for cross in s.j.UNIFORMS)
    if len(set(hashes.values()))!=len(SEEDS):
        raise ValueError('Confirmation networks have overlapping A hashes.')
    atomic_csv(manifests,root/'confirmation'/'dataset_manifest.csv')
    dispatch(root,digest,config,'confirmation/uniform',all_uniform,workers)
    for item in new:
        data=s.j.load_data(root,digest,config,item)
        template=[job for job in all_uniform if job[0]==item]
        outcomes=[s.j.i41.required(root,digest,s.run_key(*job[:3])+'_DONE') for job in template]
        path={cross:c['arrays']['a'] for cross,c in zip(s.j.UNIFORMS,outcomes)} if all(
            c['recovery'][0]['termination']=='CONVERGED' for c in outcomes) else None
        blocks=None
        if any(row['score']=='REPRO' for row in selected):
            estimates=[]
            for job in parent.block_tasks(item,'estimated',alternate=False):
                key=s.j.task_name(job)
                stored=unit(root,digest,key+'_DONE',lambda:s.j.fit_block(root,digest,config,job,data,key,lambda x:None))
                if stored['runtime'][0]['termination']=='CONVERGED':
                    estimates.append(stored['a'])
            blocks=estimates if len(estimates)==2 else None
        scores,_=s.j.relevance(np.hstack(data['param']['A']),path,blocks)
        for row in selected:
            score,low,arch,b=row['score'],row['low'],row['architecture'],row['b']
            if score not in scores:
                continue
            weights=scores[score][4]
            try:
                precision=s.allocation(weights,b,low,arch)
            except ValueError:
                continue
            spec=s.registered_spec(row['method'],precision,'budgeted',low,budget=b)
            orig=s.registered_spec(f'{score}-{low}-600',s.j.edge_precision(weights,low),'reference',low)
            delta=b*(600-low)
            mean=s.registered_spec(f'MEAN-D{delta}',s.j.uniform(20,600.-delta/380),'mean',low)
            jobs.extend((item,'estimated',entry,config['budget']) for entry in (spec,orig,mean))
    dispatch(root,digest,config,'confirmation/selective',jobs,workers)
    terminal=[]
    for item,nuisance,spec,_ in { (x[0]['seed'],x[0]['rho'],x[2]['method']):x for x in all_uniform+jobs }.values():
        case=s.j.i41.required(root,digest,s.run_key(item,nuisance,spec)+'_DONE')
        terminal.append(dict(case['recovery'][0],**s.spec_metadata(spec)))
    atomic_csv(terminal,root/'confirmation_results.csv')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=STAGES,default='report')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--defer-confirmation',action='store_true')
    args=parser.parse_args()
    if args.workers<1:
        parser.error('--workers must be positive.')
    config,items=configuration(args.results_dir.resolve())
    digest=s.j.g.A.configuration_digest(config)
    root=s.j.g.A.native(args.results_dir)
    root.mkdir(parents=True,exist_ok=True)
    workers=min(args.workers,psutil.cpu_count(logical=False) or 1,
                max(1,int(psutil.virtual_memory().available/2**30-1.5)))
    phases=STAGES[:STAGES.index(args.through_stage)+1]
    if args.through_stage!='smoke':
        phases=tuple(x for x in phases if x!='smoke')
    with exclusive_run(root/'_RUNNING.lock'):
        manifest=root/'experiment_config.json'
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text())!=config:
                parser.error('Resume requires --resume and the frozen 41K configuration.')
        else:
            atomic_json(config,manifest)
        atomic_json(config['code'],root/'implementation_manifest.json')
        atomic_json(config['historical_hashes'],root/'historical_input_hashes.json')
        plans=None
        try:
            for name in phases:
                marker=root/name/'_COMPLETED.json'
                if marker.exists():
                    prior=json.loads(marker.read_text())
                    if prior['digest']!=digest:
                        raise ValueError(f'Stage digest mismatch for {name}.')
                    if not (prior.get('deferred') and not args.defer_confirmation):
                        continue
                atomic_json(dict(stage=name,status='RUNNING',digest=digest,workers=workers),root/'terminal_status.json')
                start=monotonic()
                if name=='validation':
                    validate(root,config,items,workers)
                elif name=='smoke':
                    item=items[0]
                    score=s.saved_scores(config,item,'estimated')['MAG'][4]
                    spec=s.registered_spec('SMOKE',s.allocation(score,20,300,'TAPER'),'budgeted',300,budget=20)
                    dispatch(root/'smoke'/'work',digest,config,'smoke',[(item,'estimated',spec,2)],workers,
                             destination=root/'smoke')
                else:
                    if plans is None:
                        plans=acquire_plan(root,digest,config,items)
                        plan_resources(root,config,plans,workers)
                        saved=unit(root,digest,'EXTRA_SHUFFLE_PLAN')
                        if saved is not None:
                            replay_extra(root,digest,plans,saved)
                    stage(root,digest,config,items,plans,name,workers,args.defer_confirmation)
                atomic_json(dict(digest=digest,seconds=monotonic()-start,
                                 deferred=args.defer_confirmation and name in ('confirmation','report')),marker)
            atomic_json(dict(status='COMPLETED',stage=args.through_stage,digest=digest),root/'terminal_status.json')
        except BaseException as exc:
            atomic_json(dict(status='FAILED',stage=name,digest=digest,error=repr(exc),traceback=format_exc()),
                        root/'terminal_status.json')
            raise


if __name__=='__main__':
    main()
