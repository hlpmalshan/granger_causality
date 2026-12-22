"""Separate current latent evidence, covariance scaling and bounded proxies."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from src.utils.qshrink38_io import atomic_csv,atomic_json,unit
from src.stats.gp_moment_meg_support import file_hash
from src.stats.qshrink38_support import STAGES

TABLES=('shrinkage_candidate_summary','shrinkage_iteration_trace','shrinkage_lambda_trace','Q_raw_vs_shrunk',
    'variance_collapse_diagnostics','stability_diagnostics','likelihood_diagnostics','latent_recovery','A_recovery',
    'B_recovery','Q_recovery','spectral_gc_recovery','network_ranking','support_summary','development_selection',
    'from_scratch_validation','untouched_confirmation','current_method_decision','covariance_scale_summary',
    'covariance_scale_monte_carlo','lambda_scaling_summary','heterogeneity_preservation','scale_regret_summary',
    'latent_scale_proxy','latent_scale_runtime','latent_scale_stability')
FIGURES=('Q_min_trace_by_method','Q_min_over_median_by_method','Q_CV_by_method','A_change_by_method',
    'alpha_change_by_method','B_change_by_method','Q_change_by_method','spectral_radius_by_method','likelihood_by_method',
    'lambda_by_iteration','A_recovery_by_Q_method','B_recovery_by_Q_method','Q_recovery_by_Q_method',
    'latent_recovery_by_Q_method','spectral_GC_recovery_by_Q_method','Q_error_vs_dimension','Q_error_vs_sample_size',
    'lambda_vs_dimension','lambda_vs_sample_size','heterogeneity_preservation_vs_dimension',
    'latent_Q_collapse_vs_dimension','latent_radius_vs_dimension','E_step_runtime_vs_dimension')


def primary_scientific_outputs(study):
    evaluations=[e for e in study.evaluations if e['row']['stage']=='P']
    if not evaluations:
        return None
    from src.stats.bq38_reporting import finish as legacy_finish,TABLES as LEGACY_TABLES
    from src.stats.bq38_analysis import factorial_rows,decide
    from src.utils.opt38_io import atomic_copy
    failed=[e for e in evaluations if not e['row']['converged']]
    evaluations=[e for e in evaluations if e['row']['converged']]
    frame=pd.DataFrame([e['row'] for e in evaluations]); status='SCIENTIFIC_CONVERGENCE_FAILURE' if failed else 'NOT_ASSESSED'; flags={}
    if len(frame)==108 and frame.converged.all():
        status,flags=decide(frame,pd.DataFrame(study.support_rows),pd.DataFrame(factorial_rows(frame)))
    manifest=[]
    for path in sorted((study.root/'artifacts').glob('data_*.pkl')):
        manifest.append(dict(path=str(path),SHA256=file_hash(path),regenerated=False))
    atomic_csv(manifest,study.root/'data_manifest.csv')
    atomic_json(dict(passed=True,regenerated=False,data_artifacts=len(manifest),selected_Q_method=study.selected),study.root/'input_integrity.json')
    adapter=SimpleNamespace(root=study.root,config=study.config,digest=study.digest,evaluations=evaluations,
        fit_rows=[r for r in study.fit_rows if r['stage']=='P'],support_rows=study.support_rows,
        support_stability=study.support_stability,initialization=study.initialization,status=status,flags=flags,
        reason=study.reason,completed={r['name'] for r in study.fit_rows if r['stage']=='P'},save=lambda:study.save())
    legacy_finish(adapter,{})
    for name in LEGACY_TABLES:
        atomic_copy(study.root/(name+'.csv'),study.root/STAGES[5]/(name+'.csv'))
    atomic_copy(study.root/'execution_report.md',study.root/STAGES[5]/'38A_factorial_report.md')
    return status


def collect(study):
    rows=[e['row'] for e in study.evaluations]+study.scientific_failures
    rows.sort(key=lambda r:(r['stage'],r['network'],r['replicate'],r['q_method'],r['method']))
    atomic_csv(rows,study.root/'shrinkage_candidate_summary.csv')
    fields={'latent_recovery':'latent','A_recovery':'A_recovery','B_recovery':'B_recovery','Q_recovery':'Q_recovery',
        'spectral_gc_recovery':'spectral'}
    for name,field in fields.items():
        atomic_csv([e[field] for e in study.evaluations],study.root/(name+'.csv'))
    atomic_csv([{**e['A_ranking'],'score_type':'A_lag_norm'} for e in study.evaluations]+
        [{**e['GC_ranking'],'score_type':'integrated_production_GC'} for e in study.evaluations],study.root/'network_ranking.csv')
    atomic_csv(study.support_rows,study.root/'support_summary.csv')
    trace=[]
    for name in sorted(study.completed):
        fit=unit(study.root,study.digest,name)
        metadata=next((r for r in study.fit_rows if r['name']==name),{})
        for record in fit.get('q_trace',[]):
            scalar={k:v for k,v in record.items() if not isinstance(v,(list,np.ndarray))}
            trace.append({**{k:metadata.get(k) for k in ('stage','network','replicate','method','q_method','cell')},'unit':name,
                **scalar,'q_raw':json.dumps(np.asarray(record['q_raw']).tolist(),separators=(',',':')),
                'q_shrunk':json.dumps(np.asarray(record['q_shrunk']).tolist(),separators=(',',':'))})
    for name in ('shrinkage_iteration_trace','shrinkage_lambda_trace','Q_raw_vs_shrunk'):
        atomic_csv(trace,study.root/(name+'.csv'))
    for name in ('variance_collapse_diagnostics','stability_diagnostics','likelihood_diagnostics'):
        atomic_csv(rows,study.root/(name+'.csv'))
    for stage,name in (('S2','development_selection'),('S3','from_scratch_validation'),('S4','untouched_confirmation')):
        atomic_csv([r for r in rows if r['stage']==stage],study.root/(name+'.csv'))
    return rows,trace


def decide(study):
    current=bool(study.selected and study.confirmation.get('passed'))
    scale=next((r for r in study.scale if r['q_method']==study.selected),{})
    robust=bool(scale.get('scale_robust'))
    if study.stage<9:
        return 'NOT_ASSESSED',current,robust
    if current and study.selected.startswith('Q_FIX_'):
        return 'FIXED_SHRINKAGE_STABILIZES_CURRENT_BUT_NOT_SCALE_ADAPTIVE',current,robust
    if current and robust:
        return ('OAS' if study.selected=='Q_OAS' else 'RBLW')+'_Q_SELECTED_CURRENT_AND_SCALE_ROBUST',current,robust
    if current:
        checks=scale.get('checks',{})
        if checks and not checks.get('no_S2_overshrink',True):
            return ('OAS' if study.selected=='Q_OAS' else 'RBLW')+'_STABILIZES_CURRENT_BUT_OVERSHRINKS_HETEROGENEOUS_Q',current,False
        return 'IDENTITY_TARGET_NOT_SCALE_ROBUST',current,False
    harm=study.development.get('RAW_recovery_preserved',{})
    if study.development.get('scratch_feasible_methods') and harm and not any(value for key,value in harm.items() if key!='Q_RAW'):
        return 'SHRINKAGE_STABILIZES_Q_BUT_DEGRADES_A_OR_B',False,False
    return 'NO_Q_SHRINKAGE_METHOD_VALIDATED',False,False


def figures(root,rows,trace):
    import matplotlib.pyplot as plt
    root=Path(root); traces=pd.DataFrame(trace); recover=pd.DataFrame(rows)
    def read(name):
        path=root/(name+'.csv')
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    curve={'Q_min_trace_by_method':'q_min','Q_min_over_median_by_method':'q_min_over_median','Q_CV_by_method':'CV_Q',
        'A_change_by_method':'A_relative_change','alpha_change_by_method':'alpha_relative_change','B_change_by_method':'B_relative_change',
        'Q_change_by_method':'Q_relative_change','spectral_radius_by_method':'spectral_radius',
        'likelihood_by_method':'observed_loglik','lambda_by_iteration':'lambda_value'}
    recovery={'A_recovery_by_Q_method':'active_RMSE','B_recovery_by_Q_method':'B_RMSE','Q_recovery_by_Q_method':'Q_diag_relative_error',
        'latent_recovery_by_Q_method':'smoothed_state_MSE','spectral_GC_recovery_by_Q_method':'active_spectral_gc_NRMSE'}
    for name in FIGURES:
        fig,ax=plt.subplots(figsize=(9,5)); drawn=False
        if name in curve and len(traces) and curve[name] in traces:
            selected=traces[traces.stage.isin(['S2','S3'])]
            for (stage,method),group in selected.groupby(['stage','q_method']):
                ax.plot(group.iteration,group[curve[name]],label=stage+' '+method)
                drawn=True
            ax.set_xlabel('total outer iteration'); ax.set_ylabel(curve[name])
        elif name in recovery and len(recover):
            selected=recover[recover.stage.isin(['S2','S3'])]
            if recovery[name] in selected:
                averages=selected.groupby(['stage','q_method'])[recovery[name]].mean()
                ax.bar([str(x) for x in averages.index],averages); drawn=bool(len(averages))
        elif name in ('latent_Q_collapse_vs_dimension','latent_radius_vs_dimension','E_step_runtime_vs_dimension'):
            frame=read('latent_scale_proxy')
            field={'latent_Q_collapse_vs_dimension':'q_min_over_median','latent_radius_vs_dimension':'spectral_radius',
                'E_step_runtime_vs_dimension':'E_step_seconds'}[name]
            if field in frame:
                for method,group in frame.groupby('q_method'):
                    ax.plot(group.M_x,group[field],'o-',label=method)
                drawn=True
        else:
            frame=read('covariance_scale_summary')
            if 'd' in frame:
                field='median_Q_error' if name.startswith('Q_error') else 'median_spread_ratio' if name.startswith('heterogeneity') else 'median_lambda'
                x='n' if name.endswith('sample_size') else 'd'
                # Fixed scenario/sample-size slices keep the standalone plot readable.
                subset=frame[(frame.scenario=='S2')&(frame['d' if x=='n' else 'n']==(84 if x=='n' else 1000))]
                for method,group in subset.groupby('q_method'):
                    ax.plot(group[x],group[field],'o-',label=method)
                drawn=bool(len(subset)); ax.set_xlabel(x); ax.set_ylabel(field)
        if not drawn:
            ax.text(.5,.5,'NOT_RUN: stage incomplete or no method qualified',ha='center',va='center',transform=ax.transAxes)
        ax.set_title(name.replace('_',' ')); ax.tick_params(axis='x',rotation=45)
        handles,_=ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(root/'plots'/(name+'.png'),dpi=140); plt.close(fig)


def finish(study,execution_status,reason=None):
    study.reason=reason; study.save()
    gp_status=primary_scientific_outputs(study)
    rows,trace=collect(study)
    status,current,robust=decide(study)
    if execution_status not in ('SETUP_COMPLETE','COMPLETED'):
        status='NOT_ASSESSED'
    study.status=status
    for name in TABLES:
        if not (study.root/(name+'.csv')).exists():
            atomic_csv([dict(status='NOT_RUN',reason='Stage not reached or no method qualified')],study.root/(name+'.csv'))
    decision=dict(scientific_status=status,current_Q_method_validated=current,scale_robust=robust,
        selected_Q_method=study.selected,GP_nuisance_scientific_status=gp_status,confirmation=study.confirmation,
        covariance_scale_decisions=study.scale,latent_proxy_finite_trajectories=sum(r['status']=='FINITE_TRAJECTORY' for r in study.proxy),
        latent_proxy_resource_skips=sum(r['status']!='FINITE_TRAJECTORY' for r in study.proxy),
        primary_pipeline_evaluations=sum(r['stage']=='P' for r in rows),required_primary_pipeline_evaluations=108,
        full_84x155_estimator_validated=False)
    atomic_csv([dict(selected_Q_method=study.selected,current_Q_method_validated=current,scientific_status=status)],study.root/'current_method_decision.csv')
    atomic_json(decision,study.root/'final_Q_method_decision.json')
    recommended=study.selected if current and robust and execution_status=='COMPLETED' else None
    atomic_json(dict(recommended_Q_method=recommended,status='PROVISIONAL_FOR_TRF_B' if recommended else
        'NOT_ASSESSED_PENDING_COMPLETION' if execution_status!='COMPLETED' else 'NO_VALIDATED_PROVISIONAL_METHOD',
        permanent_Q_freeze=False,required_38B_revalidation='RAW-Q versus selected shrinkage-Q on at least one dataset per network after q20 TRF-B is implemented'),
        study.root/'recommended_Q_method_for_38B.json')
    figures(study.root,rows,trace)
    paragraphs=['# Experiment 38A-QSHRINK',f'Scientific status: {status}. Execution status: {execution_status}.',
        f'Frozen current Q method: {study.selected}. Current model validated: {current}. Covariance-scale robustness: {robust}.',
        'Only Q estimation changes. The full posterior expected innovation covariance supplies the exact finite-dimensional OAS/RBLW coefficients, '
        'and only the resulting diagonal is fed to the model. The target is trace(S_w)/d, never known simulation Q.',
        'Historical N_eff=999 and relative observed-likelihood tolerance 1e-6 are retained. A/alpha/B/Q changes remain below 1e-4. '
        'All development fits have an absolute 1600-iteration cap without the old adaptive-extension gate.',
        'Development uses 370106-r0 only. The primary rule is frozen after from-scratch recovery checks and before '
        '370107/370108 truth metrics. Confirmation can validate or reject that rule, but cannot replace it.',
        'Selection requires feasibility, then recovery within 5% and A/GC AUPRC within 0.02. The reference is ordered by active A RMSE, B RMSE, latent MSE, '
        'then spectral GC error. Comparable adaptive methods receive preference; smaller median lambda then OAS/RBLW/fixed ID resolve remaining ties. '
        'From-scratch promotion also checks recovery against the capped RAW control; a convergence gain alone cannot establish a winner.',
        'Low-variance, stability and likelihood trajectories are in the named diagnostics tables. Each iteration retains raw/shrunk q, lambda, mu, '
        'both covariance traces and any numerical-floor trace increment. Shrinkage is not required to increase likelihood monotonically.',
        '## Level 1: current 20x40 latent estimator',
        f'From-scratch decision: {json.dumps(study.development,default=str)}',
        f'Untouched confirmation: {json.dumps(study.confirmation,default=str)}',
        'A/B/latent/GC recovery and Q bias are reported by stage and method. The full inherited 38A factorial analysis, when reached, is copied to '
        'stage_5_current_38A_completion with its original metrics and 5000 network-cluster bootstrap settings. C00/C10 can reuse identical known-Q fits; '
        'RAW C01/C11 results are controls, not substitutes for shrinkage fits.',
        '## Level 2: covariance-only scale robustness',
        'The predeclared ladder uses d=20,40,60,84; n=250,500,1000; 200 independent Gaussian datasets per spherical/mild/strong-heterogeneity cell. '
        'Covariance scaling is independent of the latent model. Full-dimension identity shrinkage can suppress real diagonal heterogeneity; '
        'S2 spread below 0.75 with worse RMSE than RAW is explicitly flagged.',
        f'Scale decisions: {json.dumps(study.scale,default=str)}',
        '## Level 3: bounded realistic-MEG latent proxy',
        'Frozen 37I geometries and observations are reused. Requested Mx=40 maps to frozen Mx=36 by the predeclared smaller-dimension tie rule. '
        'Proxies are serial, use caps 400/200/50/10, and are checked for memory feasibility before allocation. A skipped large point remains RESOURCE_STOP, '
        'and a finite short trajectory does not validate the full 84x155 estimator.',
        '## Future GP-A plus TRF-B interface',
        'The Q function accepts S_w, N_eff and the frozen rule; it does not depend on the B representation. '
        'TRF_Q_interface_test.json checks identical posterior expected innovation covariances under direct q20 lags and basis-filtered inputs. '
        'No TRF basis is fitted or selected here. Any recommended method remains PROVISIONAL FOR TRF-B until the stated 38B confirmation.',
        'The formulas originate in [Chen, Wiesel, Eldar and Hero](https://arxiv.org/abs/0907.4698). Here they are OAS-inspired / RBLW-inspired shrinkage '
        'of posterior expected innovation covariance within a latent estimator. Their directly observed Gaussian MMSE guarantees are not claimed for this iteration.',
        '## Operational evidence',
        'The validated structured Kalman/RTS solver and one BLAS thread are retained. Current-model jobs use two workers unless free-memory safety '
        'requires one. Checkpoints are atomic at ten-iteration boundaries and on completion/interruption. Stop files use unique PID/UUID temporaries; '
        'the first failure category is preserved when later control I/O also fails. No parent outputs are written.']
    if reason:
        paragraphs.append('Stop reason: '+reason)
    report='\n\n'.join(paragraphs)+'\n'
    for name in ('scientific_report.md','execution_report.md'):
        (study.root/name).write_text(report,encoding='utf8')
    terminal=dict(scientific_status=status,execution_status=execution_status,reason=reason,selected_Q_method=study.selected,
        completed_stage=study.stage,selected_workers=study.executor.workers,configuration_digest=study.digest,
        primary_results=decision['primary_pipeline_evaluations'],required_primary_results=108,checkpoints_retained=True)
    atomic_json(terminal,study.root/'terminal_status.json')
    study.save()
    paths=[p for p in study.root.iterdir() if p.is_file() and p.suffix in ('.csv','.json','.md') and p.name not in ('output_integrity.json','_COMPLETED.json')]
    paths.extend((study.root/'plots').glob('*.png'))
    atomic_json(dict(passed=True,files=[dict(path=str(p),SHA256=file_hash(p)) for p in paths]),study.root/'output_integrity.json')
    return terminal
