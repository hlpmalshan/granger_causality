"""Resume 40G with the audited reduced nuisance-refinement grid."""
import argparse
import copy
import json
import sys
from contextlib import redirect_stderr,redirect_stdout
from functools import partial
import numpy as np
import pandas as pd
from src.stats.reduced40g_data import ROOT,SOURCE,CACHE,PROPOSED,parent,config,old_unit,migrate_model,original,unit
from src.stats.reduced40g_execution import Executor
from src.stats.reduced40g_work import eligible,selectors,check_refit
from src.stats.reduced40g_reporting import save
from src.utils.qshrink38_io import atomic_json,atomic_csv
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.gp_nonvar_model_checkpoint import load_model
from experiments.experiment_40g_recurrent_step_size_trajectories import Progress,folders


def classify(audit,grid):
    rows=[]
    for ids,case in audit.groupby(['seed','rho','start']):
        reduced=case[case.apply(lambda r:r.anchor in grid[r.path],axis=1)]
        top=lambda f:f.sort_values(['validation_likelihood','anchor','path'],ascending=[False,True,True]).iloc[0]
        fa,ra=top(case),top(reduced)
        full_gc=case.GC_AUPRC.max();reduced_gc=reduced.GC_AUPRC.max()
        rows.append(dict(zip(('seed','rho','start'),ids),oracle_full_GC_AUPRC=full_gc,
            oracle_reduced_GC_AUPRC=reduced_gc,omission_regret=full_gc-reduced_gc,
            oracle_full_GC_NRMSE=case.GC_NRMSE.min(),oracle_reduced_GC_NRMSE=reduced.GC_NRMSE.min(),
            full_selected=fa.tag,reduced_selected=ra.tag,full_selected_GC_AUPRC=fa.GC_AUPRC,reduced_selected_GC_AUPRC=ra.GC_AUPRC,
            full_selection_regret=full_gc-fa.GC_AUPRC,reduced_selection_regret=reduced_gc-ra.GC_AUPRC,
            full_oracle=case.sort_values(['GC_AUPRC','anchor'],ascending=[False,True]).iloc[0].tag,
            reduced_oracle=reduced.sort_values(['GC_AUPRC','anchor'],ascending=[False,True]).iloc[0].tag))
    return pd.DataFrame(rows)


def choose_grid(audit):
    grid=copy.deepcopy(PROPOSED);changes=[]
    while True:
        report=classify(audit,grid)
        affected=(report.groupby('seed').omission_regret.median()>=.02).sum()
        if affected<2:
            return grid,report,changes
        best=None
        for p,r in sorted(set(zip(audit.path,audit.anchor))):
            if r in grid[p] or p==original.BASE:
                continue
            trial=copy.deepcopy(grid);trial[p]=sorted(trial[p]+[int(r)])
            tmp=classify(audit,trial)
            rank=((tmp.groupby('seed').omission_regret.median()>=.02).sum(),tmp.omission_regret.sum())
            if best is None or rank<best[0]:
                best=(rank,trial,p,int(r))
        if best is None or best[0]>=(affected,report.omission_regret.sum()):
            return grid,report,changes
        _,grid,p,r=best
        changes.append(dict(path=p,anchor=r,reason='Material omission in median starts on at least two independent completed development networks'))


def inventory(cfg,digest,all_cases):
    oldcfg=cfg['original_digest']
    names={p.stem for p in (SOURCE/'artifacts').glob('*.pkl')}
    newnames={p.stem for p in (ROOT/'artifacts').glob('*.pkl')}
    pointers={p.name.removesuffix('.pkl.model.json'):p for p in (SOURCE/'checkpoints').glob('*.pkl.model.json')}
    rows=[];migrations=[];work=[]
    for item in all_cases:
        ident=original.key(item)
        work.append(dict(item,case=ident,original_full_generation='GENERATE_'+ident in names,
                         reduced_generation='GENERATE_'+ident in newnames,reduced_evaluation='EVAL_'+ident in newnames))
        for p in original.TRAJECTORIES:
            for r in (0,)+original.GRID:
                tag=f'{p}_{r:03d}';n=f'{ident}_{tag}';model='REFIT_'+n
                complete='NUISANCE_'+n in names or 'NUISANCE_'+n in newnames
                chosen=r in cfg['reduced_grid'][p]
                partial_present=model in pointers and not complete
                status=('INITIALIZATION_DIAGNOSTIC' if r==0 else 'COMPLETED_ELIGIBLE' if complete and chosen else
                    'COMPLETED_EXCLUDED' if complete else 'INCOMPLETE_ELIGIBLE' if chosen and partial_present else
                    'PENDING_ELIGIBLE' if chosen else 'NO_REFIT_REQUIRED')
                rows.append(dict(item,case=ident,path=p,anchor=r,eligible=chosen,status=status,
                    original_refit='NUISANCE_'+n in names,original_observable_score='SCORES_'+n in names,
                    originally_partial=partial_present,recurrent_state=f'STATE_{ident}_{p}_{r:03d}' in names or
                        f'STATE_{ident}_{p}_{r:03d}' in newnames))
                if partial_present and chosen:
                    state=old_unit(cfg,f'STATE_{ident}_{p}_{r:03d}')
                    base=dict(param=state['param'],anchor=r)
                    migrate_model(ROOT,cfg,digest,model,partial(check_refit,name=model,base=base))
                    cp=load_model(ROOT/'checkpoints'/(model+'.pkl'),digest)
                    migrations.append(dict(name=model,sweep=cp.sweep,verified=True))
    atomic_csv(rows,ROOT/'candidate_eligibility_summary.csv')
    atomic_json(dict(original_configuration_digest=oldcfg,revised_configuration_digest=digest,
        reduced_grid=cfg['reduced_grid'],cases=work,partial_checkpoints=migrations,
        incomplete_recompute=[],reuse_basis=cfg['migration_basis'],
        note='Original content hashes checked on reads. Original files and digest stay in the parent directory.',
        candidate_inventory='reduced/candidate_eligibility_summary.csv'),SOURCE/'checkpoint_migration_manifest.json')
    return pd.DataFrame(rows),migrations


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--request-stop',action='store_true')
    args=parser.parse_args()
    if args.request_stop:
        atomic_json(dict(reason='User requested reduced 40G stop'),ROOT/'GRACEFUL_STOP.json')
        return
    folders(ROOT)
    with exclusive_run(SOURCE/'_RUNNING.lock'),(ROOT/'logs/execution.log').open('a',encoding='utf8') as log:
        old,old_digest=parent()
        status=json.loads((SOURCE/'terminal_status.json').read_text())
        if status['execution_status'] not in ('GRACEFUL_STOPPED','RESOURCE_STOP'):
            raise ValueError(f'Expected a stopped original run, got {status["execution_status"]}')
        (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
        ids=unit(SOURCE,old_digest,'NETWORKS')
        dev=original.cases(old['development_seeds'],'DEV')
        conf=original.cases(ids['seeds'],'CONF')
        audit_cases=[item for item in dev if unit(SOURCE,old_digest,'GENERATE_'+original.key(item)) is not None]
        proposed=config(old,old_digest,PROPOSED)
        audit_digest=original.configuration_digest(dict(config=proposed,role='AUDIT'))
        audit_root=ROOT/'_audit'/audit_digest[:12]
        folders(audit_root)
        costs=[]
        with redirect_stdout(log),redirect_stderr(log),Progress(ROOT,len(audit_cases)+72,sys.__stderr__) as bar:
            def run(executor,kind,item):
                name=kind+'_'+original.key(item)
                bar.set(name,len(costs))
                value,cost=executor.run(name,dict(kind=kind,item=item,meta=dict(item,kind=kind,unit=name)))
                costs.append(cost)
                atomic_csv(costs,ROOT/'runtime_summary.csv')
                return value
            ex=Executor(audit_root,audit_root/'_cache',proposed,audit_digest,'40G_REDUCED_AUDIT',1,bar)
            try:
                audit=pd.DataFrame([r for item in audit_cases for r in run(ex,'AUDIT',item)])
            finally:
                ex.close()
            if audit.empty:
                raise ValueError('No completed development full-grid cases available for reduction audit')
            grid,report,changes=choose_grid(audit)
            cfg=config(old,old_digest,grid);digest=original.configuration_digest(cfg)
            frozen=SOURCE/'reduced_grid_config.json'
            record=dict(configuration_digest=digest,original_configuration_digest=old_digest,configuration=cfg,
                eligibility=grid,refits_per_case=sum(map(len,grid.values())),adjustments=changes,
                audit_only_completed_development=True,audited_networks=sorted(map(int,audit.seed.unique())),
                materiality=.02,systematic_rule='Median omission >=0.02 on at least two independent completed development networks')
            if frozen.exists() and json.loads(frozen.read_text())!=record:
                raise ValueError('Frozen reduced continuation config changed')
            atomic_json(record,frozen)
            atomic_json(cfg,ROOT/'experiment_config.json')
            atomic_csv(report,SOURCE/'full_vs_reduced_grid_audit.csv')
            atomic_csv(audit,ROOT/'supplementary_full_grid_audit_metrics.csv')
            for n in ('STARTS','NETWORKS'):
                unit(ROOT,digest,n,lambda:unit(SOURCE,old_digest,n))
            candidates,migrations=inventory(cfg,digest,dev+conf)
            atomic_csv(candidates,SOURCE/'candidate_eligibility_summary.csv')
            pending=int(candidates.status.isin(['PENDING_ELIGIBLE','INCOMPLETE_ELIGIBLE']).sum())
            oldtime=pd.read_csv(SOURCE/'runtime_summary.csv')
            measured=float(oldtime[oldtime.kind=='GENERATE'].wall_seconds.median()/3600)
            wall=np.array([json.loads(p.read_text())['wall_seconds'] for p in (SOURCE/'checkpoints').glob('REFIT_*.model.json')
                           if json.loads(p.read_text())['iteration']>=80])
            refit_med=float(np.median(wall)) if len(wall) else 130.
            # Sweep updates exclude validation scoring, state diagnostics and I/O.
            fit_hours=pending*refit_med/3600
            recurrent=pd.read_csv(SOURCE/'pilot_trajectory_summary.csv').recurrent_seconds.sum()/3600
            timing=dict(pending_upper_bound_refits=pending,median_recorded_refit_update_seconds=refit_med,
                remaining_refit_update_hours_upper_at_median=fit_hours,original_case_generation_hours_median=measured,
                recurrent_update_hours_per_case_pilot=recurrent,uncompleted_recurrent_states=int((~candidates.recurrent_state).sum()),
                audit_spectral_and_checkpoint_IO_hours=float(sum(x['wall_seconds'] for x in costs)/3600),
                held_out_evaluation='Selected and required oracle models only. No measured evaluation case at migration.',
                projected_remaining_hours=[round(fit_hours*1.55+12,1),round(fit_hours*1.9+30,1)],
                limitations='Heuristic range includes diagnostics, validation, checkpoint overhead, fresh C baselines and held-out scoring. Cache reuse can lower time.')
            atomic_json(timing,SOURCE/'remaining_runtime_estimate.json')
            atomic_json(dict(original_status=status,pilot_and_full_generation_cases=len(audit_cases),
                original_lock_acquired=True,verified_partial=migrations,original_results_preserved=True),
                SOURCE/'graceful_shutdown_summary.json')
            atomic_json(dict(passed=True,paired_uncertainty=cfg['uncertainty'],migration=migrations,
                refits_per_case=record['refits_per_case'],configuration_digest=digest),ROOT/'preflight_validation.json')
            if args.prepare_only:
                bar.set('Reduced 40G audit and migration ready',len(costs))
                return
            if (ROOT/'_COMPLETED.json').exists():
                return
            ex=Executor(ROOT,CACHE,cfg,digest,'40G_REDUCED',1,bar)
            try:
                results=[]
                for scope,items in [('DEV',dev),('CONF',conf)]:
                    generated=[run(ex,'GENERATE',item) for item in items]
                    freeze=dict(configuration_digest=digest,choices={original.key(i):selectors(g['pool'])
                                for i,g in zip(items,generated)})
                    if unit(ROOT,digest,scope+'_FREEZE',lambda:freeze)!=freeze:
                        raise ValueError('Frozen reduced choices changed')
                    atomic_json(freeze,ROOT/(scope.lower()+'_selection_freeze.json'))
                    results.extend(run(ex,'EVAL',item) for item in items)
                    save(ROOT,cfg,results,scope=='CONF')
                candidates,_=inventory(cfg,digest,dev+conf)
                atomic_csv(candidates,SOURCE/'candidate_eligibility_summary.csv')
                atomic_json(dict(configuration_digest=digest,execution_status='COMPLETED'),ROOT/'_COMPLETED.json')
            except BaseException as error:
                atomic_json(dict(configuration_digest=digest,execution_status=getattr(error,'category','FAILED'),
                    reason=str(error)),ROOT/'terminal_status.json')
                raise
            finally:
                ex.close()
            atomic_json(dict(configuration_digest=digest,execution_status='COMPLETED'),ROOT/'terminal_status.json')


if __name__=='__main__':
    main()
