"""Preserve the scientific reports and add separate execution-layer evidence."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.stats.bq38_reporting import finish as scientific_finish
from src.stats.restart38_support import STAGES
from src.utils.gp_nonvar_io import atomic_json,atomic_csv
from src.stats.gp_moment_meg_support import file_hash
from src.utils.opt38_io import atomic_copy

NEW_TABLES=('kalman_rts_equivalence','kalman_rts_array_errors','kalman_rts_one_iteration_regression',
    'kalman_rts_multi_iteration_regression','kalman_rts_benchmark','kalman_filter_profile','rts_profile','e_step_profile',
    'parallelism_benchmark','parallelism_resource_summary','adaptive_extension_log','near_convergence_diagnostics',
    'convergence_iteration_summary','fit_runtime_summary','dataset_runtime_summary','cell_runtime_summary',
    'method_runtime_summary','pipeline_runtime_summary','resource_samples','checkpoint_overhead','worker_utilization')
NEW_FIGURES=('kalman_rts_solver_speedup','kalman_runtime_breakdown','rts_runtime_breakdown','parallel_speedup',
    'parallel_efficiency','RAM_vs_workers','iterations_to_convergence_by_cell_method','adaptive_extension_trace',
    'production_wall_time_by_method','production_wall_time_by_cell')


def execution_tables(root,study,executor):
    root=Path(root)
    fits=study.fit_rows if study else []
    costs=list(study.costs.values()) if study else []
    atomic_csv(fits or [dict(status='NOT_RUN')],root/'fit_runtime_summary.csv')
    frame=pd.DataFrame(costs)
    for keys,name in ((['network','replicate'],'dataset_runtime_summary'),(['cell'],'cell_runtime_summary'),(['method'],'method_runtime_summary')):
        rows=[]
        if len(frame):
            for values,group in frame.groupby(keys,dropna=False):
                values=values if isinstance(values,tuple) else (values,)
                rows.append({**dict(zip(keys,values)),'wall_seconds':float(group.wall_seconds.sum()),
                    'CPU_seconds':float(group.CPU_seconds.sum()),'peak_RAM_bytes':int(group.peak_RAM_bytes.max())})
        atomic_csv(rows or [dict(status='NOT_RUN')],root/(name+'.csv'))
    atomic_csv([dict(work_units=len(costs),summed_work_unit_wall_seconds=sum(c['wall_seconds'] for c in costs),
        resource_scope='38A-R execution only; reused fits contribute zero new fitting time')],root/'pipeline_runtime_summary.csv')
    atomic_csv([dict(name=name,checkpoint_seconds=cost.get('checkpoint_seconds',0.),checkpoint_writes=cost.get('checkpoint_writes',0))
        for name,cost in (study.costs.items() if study else [])] or [dict(status='NOT_RUN')],root/'checkpoint_overhead.csv')
    extensions=[]; convergence=[]; e_profiles=[]
    if study:
        for name in study.completed:
            from src.utils.restart38_io import unit
            fit=unit(root,study.digest,name)
            if fit is None:
                continue
            extensions.extend(dict(name=name,**r) for r in fit.get('extension_log',[]))
            convergence.append(dict(name=name,source=fit['source'],n_iter=fit['n_iter'],converged=fit['converged'],
                extended=fit['n_iter']>1200,true_convergence_failure=False))
            e_profiles.extend(dict(name=name,**r) for r in fit.get('E_profiles',[]))
    # Failed attempts do not have a committed scientific fit. Read their
    # complete checkpoints to retain the 1200/1600 boundary diagnostics.
    if study:
        from src.utils.gp_nonvar_model_checkpoint import load_model
        existing={r['name'] for r in convergence}
        for pointer in (root/'checkpoints').glob('*.pkl.model.json'):
            name=pointer.name.removesuffix('.pkl.model.json')
            if name in existing:
                continue
            model=load_model(root/'checkpoints'/(name+'.pkl'),study.digest)
            log=getattr(model,'restart38_extension_log_',[])
            extensions.extend(dict(name=name,**r) for r in log)
            convergence.append(dict(name=name,source='checkpoint',n_iter=model.n_iter_,converged=bool(model.converged_),
                extended=model.n_iter_>1200,true_convergence_failure=bool(not model.converged_ and (
                    model.n_iter_>=1600 or log and not log[-1]['extension_granted']))))
    for rows,name in ((extensions,'adaptive_extension_log'),(extensions,'near_convergence_diagnostics'),
        (convergence,'convergence_iteration_summary'),(e_profiles,'production_E_step_profile')):
        atomic_csv(rows or [dict(status='NOT_RUN')],root/(name+'.csv'))
    if executor and executor.samples:
        atomic_csv(executor.samples,root/'resource_samples.csv')
        atomic_csv([dict(elapsed_seconds=r['elapsed_seconds'],active_workers=r['active_workers'],
            CPU_core_equivalents=r['CPU_core_equivalents'],RSS_bytes=r['RSS_bytes']) for r in executor.samples],root/'worker_utilization.csv')


def computational_figures(root,status):
    status=status or 'SETUP_ONLY'
    import matplotlib.pyplot as plt
    root=Path(root)
    def read(name):
        path=root/(name+'.csv')
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    for name in NEW_FIGURES:
        fig,ax=plt.subplots(figsize=(8,5))
        drawn=False
        if name=='kalman_rts_solver_speedup':
            frame=read('kalman_rts_benchmark')
            if 'speedup_vs_historical' in frame:
                ax.bar(frame.solver,frame.speedup_vs_historical); drawn=True
        elif name in ('kalman_runtime_breakdown','rts_runtime_breakdown'):
            frame=read('kalman_filter_profile' if name.startswith('kalman') else 'rts_profile')
            if 'median_seconds' in frame:
                for solver,group in frame.groupby('solver'):
                    ax.plot(group.component,group.median_seconds,'o-',label=solver)
                drawn=True
        elif name in ('parallel_speedup','parallel_efficiency','RAM_vs_workers'):
            frame=read('parallelism_benchmark')
            field={'parallel_speedup':'throughput_speedup','parallel_efficiency':'parallel_efficiency','RAM_vs_workers':'peak_process_tree_RAM'}[name]
            if field in frame:
                ax.plot(frame.workers,frame[field],'o-'); drawn=True
        elif name=='iterations_to_convergence_by_cell_method':
            frame=read('fit_runtime_summary')
            if 'n_iter' in frame:
                values=frame.groupby(['cell','method']).n_iter.mean()
                ax.bar([str(x) for x in values.index],values); drawn=True
        elif name=='adaptive_extension_trace':
            frame=read('near_convergence_diagnostics')
            if 'alpha_change' in frame:
                ax.plot(np.arange(len(frame)),frame.alpha_change,'o')
                ax.axhline(1e-4,linestyle='--',color='black'); drawn=True
        else:
            grouping='method' if name.endswith('method') else 'cell'
            frame=read(grouping+'_runtime_summary')
            if 'wall_seconds' in frame:
                ax.bar(frame[grouping],frame.wall_seconds); drawn=True
        if not drawn:
            ax.text(.5,.5,'NOT_RUN: stage incomplete',ha='center',va='center',transform=ax.transAxes)
        ax.set_title(name.replace('_',' ')+' | '+status)
        ax.tick_params(axis='x',rotation=60)
        handles,_=ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(root/'plots'/(name+'.png'),dpi=140); plt.close(fig)


def computational_answers(root,solver,workers,study):
    def records(name):
        path=Path(root)/(name+'.csv')
        return pd.read_csv(path).to_dict('records') if path.exists() else []
    validation=records('kalman_rts_equivalence')
    checks={s:bool(len([r for r in validation if r.get('solver')==s])==3 and
        all(r['passed'] for r in validation if r.get('solver')==s)) for s in
        ('BLOCK_FILTER_DENSE_RTS','BLOCK_FILTER_STRUCTURED_RTS')}
    selected=next((r for r in records('kalman_rts_benchmark') if r.get('solver')==solver),{})
    parallel=next((r for r in records('parallelism_benchmark') if r.get('workers')==workers),{})
    profiles=[r for r in records('e_step_profile') if r.get('solver')==solver and
        r.get('component') not in ('total_E_step_seconds','total_filter_seconds','total_RTS_seconds') and
        pd.notna(r.get('median_seconds'))]
    dominant=max(profiles,key=lambda r:r['median_seconds']) if profiles else {}
    convergence=records('convergence_iteration_summary')
    fit_rows=study.fit_rows if study else []
    total=sum(r.get('fit_numerical_wall_seconds',0.) for r in fit_rows)
    kalman=sum(r.get('filter_seconds',0.)+r.get('RTS_seconds',0.) for r in fit_rows)
    answers=[
        ('8. Selected Kalman/RTS solver',solver),
        ('9. Exact structured filter',str(checks['BLOCK_FILTER_DENSE_RTS'])+'; array and one/multiple iteration gates must all pass before selection.'),
        ('10. Exact structured RTS',str(checks['BLOCK_FILTER_STRUCTURED_RTS'])+'; see full validation and downstream regression tables.'),
        ('11. Measured E-step speedup',str(selected.get('speedup_vs_historical','NOT_RUN'))+' times historical median E-step throughput.'),
        ('12. Largest measured E-step substage',str(dominant.get('component','NOT_RUN'))+'; median seconds '+str(dominant.get('median_seconds','NOT_RUN'))),
        ('13. Selected process worker count',str(workers)),
        ('14. Measured parallel throughput speedup',str(parallel.get('throughput_speedup','NOT_RUN'))+'; parallel efficiency '+str(parallel.get('parallel_efficiency','NOT_RUN'))),
        ('15. Fits using the adaptive extension',str(sum(r.get('extended') is True for r in convergence))+' among saved fits/checkpoints.'),
        ('16. True convergence failures',str(sum(r.get('true_convergence_failure') is True for r in convergence))+' recorded failed work units; full study complete: '+str(bool(study and len(study.evaluations)==108))),
        ('17. Current numerical fit wall-time fraction in Kalman/RTS',f'{kalman/total:.6%}' if total else 'NOT_RUN; reused fitting time is excluded.'),
        ('18. q=20 TRF readiness','The g-only inference API and arbitrary-lag/basis helpers are tested. The latent dimension remains 100; q=20/TRF fitting is inactive.')]
    return '\n\n'.join(title+'\n\n'+answer for title,answer in answers)


def finish(root,config,digest,scientific_status,execution_status,study,executor,solver,workers,reason=None):
    root=Path(root)
    if study is not None:
        scientific_finish(study,{})
        scientific_report=(root/'execution_report.md').read_text(encoding='utf8')
        scientific_report=scientific_report.replace('Completed newly fitted work units: '+str(len(study.completed))+'/90.',
            'Saved fit work units, including parent reuse: '+str(len(study.completed))+'/114.')
        scientific_report=scientific_report.replace('The one fresh C00 regression dataset offers a same-implementation runtime reference.',
            'The C00 regression reuses verified parent fits; solver benchmarks provide the current execution comparison.')
        (root/STAGES[5]/'scientific_report.md').write_text(scientific_report,encoding='utf8')
        for path in (root/'stage_3_aggregation').glob('*'):
            if path.is_file():
                atomic_copy(path,root/STAGES[5]/path.name)
    else:
        scientific_report='# 38A-R\n\nScientific study NOT_RUN.\n'
    execution_tables(root,study,executor)
    for name in NEW_TABLES:
        if not (root/(name+'.csv')).exists():
            atomic_csv([dict(status='NOT_RUN')],root/(name+'.csv'))
    computational_figures(root,execution_status)
    u_channels=1
    readiness=dict(Kalman_RTS_independent_of_q=True,accepts_precomputed_g=True,arbitrary_input_lags=True,
        basis_helper_tested=True,TRF_activated=False,current_q=2,future_q=20,latent_companion_dimension=100,
        additional_lag_design_bytes=(21-3)*1000*u_channels*8,additional_free_B_coefficient_bytes=(21-3)*20*u_channels*8,
        deterministic_drive_bytes=1000*20*8,
        statement='Increasing q from 2 to 20 does not increase latent companion-state dimension; p*M_x remains 100.',
        future_form='phi[t,r] = sum_lag G[lag,r]*u[t-lag]; g[t] = Theta @ phi[t]')
    atomic_json(readiness,root/'q20_TRF_readiness.json')
    lines=[scientific_report,'\n# 38A-R execution evidence',f'Execution status: {execution_status}',
        f'Selected solver: {solver}. Selected process workers: {workers}.',
        'Posterior arrays/statistics, one-step updates and 20-step regression results are in kalman_rts_*.csv. '
        'Failed candidates are rejected without changing the statistical model.',
        'Measured E-step medians/p90 and substage profiles are in kalman_rts_benchmark.csv, kalman_filter_profile.csv and rts_profile.csv.',
        'Parallel throughput/efficiency, aggregate RAM, available system memory and native hard-paging samples are in parallelism_benchmark.csv and parallelism_resource_summary.csv. '
        'The resource stop requires sustained critical low memory, or sustained low available memory together with substantial hard paging; isolated hard faults are diagnostic. '
        'Windows I/O-wait and swap-in/out byte counters are unavailable; native paging rates are reported separately, never as invented zeroes.',
        'The original 1200-point alpha trend and each extension decision are in adaptive_extension_log.csv. '
        'convergence_iteration_summary.csv records extension usage and true per-work-unit convergence failures.',
        'Current execution costs exclude reused fitting time. Original lifetime costs remain separately labeled. '
        'Only execution changed: no relaxed alpha, rank patience, inner CM, acceleration or cross-method B/Q warm starts.',
        '\n# q20_TRF_readiness',readiness['statement'],
        'The observed-input lag design adds 144000 bytes for one input channel at T=1000; the latent Kalman/RTS matrix sizes remain unchanged. '
        'A tested basis-filtered feature helper is infrastructure only. Future phi and Theta replace B-drive construction, not the E-step.']
    lines.insert(2,computational_answers(root,solver,workers,study))
    if reason:
        lines.append('Stop reason: '+reason)
    if study is not None and len(study.evaluations)==108:
        lines.append('Experiment 38A-R completes the original 2×2 nuisance-parameter robustness study using the unchanged statistical estimator while validating an exact, future-compatible execution path for Kalman/RTS inference. The experiment determines whether the GP-structured lag prior on A retains its advantage when B and diagonal Q are estimated, before extending the exogenous response to a q=20 TRF basis model.')
    (root/'execution_report.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    status=dict(scientific_status=scientific_status,execution_status=execution_status,reason=reason,
        phase='SETUP_COMPLETE' if execution_status is None else 'PRODUCTION_COMPLETE' if study and len(study.evaluations)==108 else 'STOPPED',
        selected_solver=solver,selected_workers=workers,primary_results=len(study.evaluations) if study else 0,
        required_primary_results=108,configuration_digest=digest,checkpoints_retained=True)
    atomic_json(status,root/'terminal_status.json')
    for stage,names in ((STAGES[1],NEW_TABLES[:4]),(STAGES[2],NEW_TABLES[4:8]+('selected_solver',)),
            (STAGES[3],NEW_TABLES[8:10]+('selected_worker_count',)),(STAGES[4],NEW_TABLES[10:])):
        for name in names:
            for suffix in ('.csv','.json'):
                source=root/(name+suffix)
                if source.exists():
                    atomic_copy(source,root/stage/source.name)
    paths=[p for p in root.glob('*') if p.is_file() and p.suffix in ('.csv','.json','.md') and
        p.name not in ('output_integrity.json','terminal_status.json','_COMPLETED.json')]
    paths.extend((root/'plots').glob('*.png'))
    atomic_json(dict(passed=True,files=[dict(path=str(p),SHA256=file_hash(p)) for p in paths]),root/'output_integrity.json')
    return status
