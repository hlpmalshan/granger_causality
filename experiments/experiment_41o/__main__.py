"""Run the 41O recency-weighted pooled inference and downstream GC experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
import shutil
import sys
from time import monotonic
from traceback import format_exc

import numpy as np
import pandas as pd
import psutil

from experiments.experiment_41o import audit, downstream, reporting, structure
from src.stats import weighted_relevance41o as s
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit
from src.utils.research_progress import duration

ROOT=Path('results/experiment_41o_recency_weighted_pooled_inference')
STAGES=('audit','smoke','structure','pilot','replication','confirmation','report')


def dispatch(root,name,worker,tasks,workers):
    results,manifest={},[]
    task_count=len(tasks)
    began=monotonic()
    tty=sys.stderr.isatty()
    with ProcessPoolExecutor(max_workers=min(workers,task_count)) as pool:
        active={pool.submit(worker,*args):key for key,args in tasks.items()}
        try:
            while active:
                finished,_=wait(active,timeout=10,return_when=FIRST_COMPLETED)
                for future in finished:
                    key=active.pop(future)
                    try:
                        results[key]=future.result()
                        manifest.append(dict(task=str(key),status='COMPLETED'))
                    except Exception as exc:
                        manifest.append(dict(task=str(key),status='FAILED',error=repr(exc),traceback=format_exc()))
                        atomic_csv(manifest,root/name/'run_manifest.csv')
                        raise
                if finished:
                    atomic_csv(manifest,root/name/'run_manifest.csv')
                if tty or finished:
                    done=len(results)
                    slots=min(len(active),workers)
                    covered=24*done//task_count
                    elapsed=monotonic()-began
                    eta=elapsed*(task_count-done)/done if done else None
                    message=(f'41O {name} [{"#"*covered}{"-"*(24-covered)}] {done}/{task_count} '
                             f'| workers {slots}/{workers} | elapsed {duration(elapsed)} | ETA {duration(eta)}')
                    print(('\r' if tty else '')+message,end='' if tty else '\n',file=sys.stderr,flush=True)
        except BaseException:
            atomic_json(dict(stage=name),root/'_PAUSE_REQUESTED')
            for pending in active:
                pending.cancel()
            raise
    if tty:
        print(file=sys.stderr)
    return results


def panels(items,confirmation=False):
    return [(item,tuple(s.n.CORE if confirmation else s.n.SCENARIOS if item['seed']==370121 else s.n.SCENARIOS[:8]))
            for item in items]


def smoke(root,digest,config,item):
    label,stream,probes=structure.source(root,digest,config,item,'N2-04')
    trials=[s.n.window(stream,start,start+1000) for start in (4000,5000)]
    weights=np.array([1.25,3.75])
    fit=unit(root,digest,'SMOKE_POOL',lambda:s.pooled_fit(root,digest,config,'SMOKE_POOL',
                                                        trials,probes[0]['param'],weights))
    spec=s.m.allocate(fit['MAG'],20,'BINARY','POOL-EWMA-050')
    name=downstream.fit(root,digest,config,item,'N2-04',6000,spec,True)
    out=s.j.i41.required(root,digest,name)
    assert out['checks']['target_samples']==1000 and spec['D']==6000 and out['recovery'][0]['iteration']==2
    atomic_csv([dict(status='PASS',weighted_sweeps=fit['iteration'],target_sweeps=2,
                     target_termination=out['recovery'][0]['termination'],minimum_gram_eigenvalue=fit['geometry']['minimum_eigenvalue'],
                     target_y_sha256=out['checks']['target_y_sha256'])],root/'smoke_results.csv')


def cost_plan(root,config,workers):
    source=Path(config['source_m'])
    pool=pd.read_csv(source/'context_estimation_diagnostics.csv')
    pool=pool.query("scenario=='S0' and method=='POOLED' and K_context==5")
    runtime=pd.read_csv(source/'runtime_convergence.csv')
    elapsed=float(runtime.query("termination=='CONVERGED'").seconds.median())
    checkpoint_sizes=[p.stat().st_size for p in (source/'restart').glob('*_POOL5.pkl')]
    expected_pilot=2*sum(map(len,downstream.PILOT.values()))*len(downstream.BASE)+2
    archived_replication=4*sum(map(len,downstream.REPLICATION.values()))*6
    max_structural=56*7*6
    atomic_json(dict(workers=workers,expected_pilot_fit_requests=expected_pilot,
                     archived_replication_fit_requests_upper_bound=archived_replication+48,
                     independent_fit_requests_upper_bound=6*sum(map(len,downstream.REPLICATION.values()))*6,
                     approximate_minutes_per_target=elapsed/60,pilot_wall_hours_before_dedup=expected_pilot*elapsed/3600/workers,
                     max_structural_requests=max_structural,archived_K5_pool_median_seconds=float(pool.seconds.median()),
                     structural_K5_equivalent_wall_hours_upper_projection=max_structural*float(pool.seconds.median())/3600/workers,
                     max_pool_restart_GiB_projection=max_structural*max(checkpoint_sizes)/2**30,
                     free_disk_GiB=shutil.disk_usage(root).free/2**30,
                     note='Planning extrapolations. Larger EWMA support and slow convergence may exceed K5 times.'),
                root/'resource_plan.json')


def downstream_stage(root,digest,config,items,checkpoints,methods,name,workers,oracle=False):
    tasks,assignments=downstream.registered_jobs(root,digest,config,items,checkpoints,methods,oracle)
    atomic_csv(assignments,root/name/'fit_manifest.csv')
    progress=dispatch(root,name,downstream.fit,tasks,workers)
    return reporting.collect(root,digest,name,assignments,progress)


def run_stage(root,digest,config,items,name,workers):
    if name=='audit':
        audit.run(root,digest,config,items)
    elif name=='smoke':
        smoke(root,digest,config,items[0])
    elif name=='structure':
        grouped=panels(items)
        dispatch(root,name,structure.stream_group,{s.g.label(item):(root,digest,config,item,scenarios)
                 for item,scenarios in grouped},workers)
        reporting.structure(root,digest,config,grouped)
    elif name=='pilot':
        grouped=[item for item in items if item['seed']==370121]
        fits,pairs=downstream_stage(root,digest,config,grouped,downstream.PILOT,downstream.BASE,name,workers,True)
        runtime=pd.read_csv(root/name/'downstream_runtime.csv').drop_duplicates('artifact')
        atomic_json(dict(completed_pilot_fits=len(runtime),median_fit_seconds=float(runtime.seconds.median()),
                         median_artifact_MiB=float(np.median([(root/'artifacts'/f'{key}.pkl').stat().st_size
                                                              for key in runtime.artifact]))/2**20,
                         converged_fits=int(fits.drop_duplicates('artifact').converged.sum())),root/'pilot_runtime.json')
    elif name in ('replication','confirmation'):
        choice=json.loads((root/'structural_selection.json').read_text())['selected']
        methods=tuple(dict.fromkeys(('UNIFORM-600','LOCAL-MAG','RANK-EWMA-050','POOL-FIXED-K5',choice,
                                     *(( 'RANK-EWMA-080',) if choice=='POOL-EWMA-080' else ()))))
        checkpoints=dict(downstream.REPLICATION)
        if name=='replication':
            evaluation=[item for item in items if item['seed']!=370121]
            pilot=pd.read_csv(root/'pilot'/'paired_method_comparisons.csv')
            returned=pilot.query("scenario=='N4-RETURN' and method==@choice and comparator=='RANK-EWMA-050' and converged")
            if len(returned) and returned.GC_AUPRC.median() < -config['thresholds']['GC_AUPRC_loss']:
                checkpoints['N4-RETURN']=(9000,11000)
            _,pairs=downstream_stage(root,digest,config,evaluation,checkpoints,methods,name,workers)
            joint=pd.concat([pilot[pilot.scenario.isin(checkpoints)],pairs],ignore_index=True)
            joint=joint.drop_duplicates(subset=[*reporting.KEY,'method','comparator'])
            evidence=reporting.evaluate_recovery(joint,choice,config['thresholds'])
            nominate=any(row['meaningful'] and row['network_seeds']>=2 and row['scenario'].startswith('N2') for row in evidence)
            atomic_json(dict(method=choice,eligible=nominate,criteria=evidence,return_in_replication='N4-RETURN' in checkpoints),
                        root/'confirmation_plan.json')
        else:
            plan=json.loads((root/'confirmation_plan.json').read_text())
            if not plan['eligible']:
                atomic_json(dict(status='SKIPPED',reason='Archived paired convergence or practical effects did not support confirmation.'),
                            root/name/'status.json')
                return
            inventory=audit.prior.prior.previous.prior.parent.h40.legacy.network_inventory()
            used={seed for run,seeds in inventory.items()
                  if run!=root.name and not run.startswith('experiment_41o_') for seed in seeds}
            if used.intersection(config['confirmation_seeds']):
                raise ValueError('A proposed independent confirmation seed appears in a historical experiment')
            evaluation=[dict(seed=seed,rho=rho,kind='new',stage='confirmation')
                        for seed in config['confirmation_seeds'] for rho in (0.,.95)]
            grouped=panels(evaluation,True)
            dispatch(root,'confirmation_structure',structure.stream_group,
                     {s.g.label(item):(root,digest,config,item,scenarios) for item,scenarios in grouped},workers)
            reporting.structure(root,digest,config,grouped,True)
            _,pairs=downstream_stage(root,digest,config,evaluation,checkpoints,methods,name,workers)
            atomic_csv(pairs,root/'independent_confirmation_results.csv')
            atomic_json(dict(status='COMPLETED',criteria=reporting.evaluate_recovery(pairs,choice,config['thresholds'])),
                        root/name/'status.json')
    elif name=='report':
        reporting.finish(root,digest,config)
        checks={filename:s.g.A.file_hash(Path(filename)) for filename in config['historical_hashes']}
        atomic_json(dict(unchanged=checks==config['historical_hashes'],files_checked=len(checks)),root/'historical_noninterference.json')
        if checks!=config['historical_hashes']:
            raise ValueError('A historical experiment input changed during 41O')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--results-dir',type=Path)
    parser.add_argument('--through-stage',choices=STAGES,default='report')
    args=parser.parse_args()
    if args.workers<1:
        parser.error('--workers must be positive')
    debug=args.through_stage=='smoke'
    path=args.results_dir or (ROOT.with_name(ROOT.name+'_smoke') if debug else ROOT)
    root=s.g.A.native(path)
    config,items=audit.configure(root.resolve(),debug)
    digest=s.g.A.configuration_digest(config)
    root.mkdir(parents=True,exist_ok=True)
    workers=min(args.workers,psutil.cpu_count(logical=False) or 1,
                max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.5)))
    with exclusive_run(root/'_RUNNING.lock'):
        manifest=root/'experiment_config.json'
        if manifest.exists() and (not args.resume or json.loads(manifest.read_text())!=config):
            parser.error('Resume requires --resume and an identical frozen 41O numerical configuration')
        (root/'_PAUSE_REQUESTED').unlink(missing_ok=True)
        atomic_json(config,manifest)
        atomic_json(config['code'],root/'implementation_manifest.json')
        cost_plan(root,config,workers)
        stages=[stage for stage in STAGES[:STAGES.index(args.through_stage)+1] if stage!='smoke' or debug]
        try:
            for stage in stages:
                marker=root/stage/'_COMPLETED.json'
                if marker.exists():
                    if json.loads(marker.read_text())['digest']!=digest:
                        raise ValueError(f'Frozen stage digest mismatch for {stage}')
                    continue
                print(f'41O {stage} | up to {workers} workers',flush=True)
                atomic_json(dict(status='RUNNING',stage=stage,digest=digest),root/'terminal_status.json')
                began=monotonic()
                run_stage(root,digest,config,items,stage,workers)
                atomic_json(dict(digest=digest,seconds=monotonic()-began),marker)
            atomic_json(dict(status='COMPLETED',stage=args.through_stage,digest=digest),root/'terminal_status.json')
        except BaseException as exc:
            atomic_json(dict(status='INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'FAILED',
                             stage=stage,digest=digest,error=repr(exc),traceback=format_exc()),root/'terminal_status.json')
            raise


if __name__=='__main__':
    main()
