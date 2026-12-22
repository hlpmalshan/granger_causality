"""38A full/partial numerical summaries, descriptive plots and execution report."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from src.stats.bq38_support import CELLS,CELL_CODES,METHODS,STAGES,atomic_csv,atomic_json,file_hash
from src.stats.bq38_analysis import PRIMARY,factorial_rows,clustered_intervals,gp_value
from src.utils.gp_nonvar_io import _commit

TABLES=('cell_method_summary','latent_recovery','A_recovery','A_norm_network_ranking','B_recovery','B_response_recovery',
    'Q_recovery','Q_residual_covariance_diagnostics','support_summary','support_stability_vs_C00',
    'spectral_gc_recovery','spectral_gc_network_ranking','spectral_attribution_Q','factorial_effects','GP_incremental_value',
    'initialization_sensitivity','decision_summary')
RESOURCE_TABLES=('resource_samples','stage_resource_summary','method_resource_summary','cell_resource_summary',
    'dataset_resource_summary','iteration_timing','run_resource_summary')
FIGURES=('four_cell_active_A_RMSE','four_cell_zero_A_RMSE','four_cell_lag_shape','four_cell_latent_correlation',
    'four_cell_A_AUPRC','four_cell_spectral_GC_NRMSE','four_cell_GC_AUPRC','B_relative_error','B_response_NMSE',
    'Q_relative_error','Q_hat_distribution','Q_offdiag_residual_energy','screen_recall_four_cells','support_Jaccard_vs_C00',
    'factorial_effects_A','factorial_effects_spectral','GP_incremental_benefit_by_cell','runtime_by_cell_method','runtime_fraction_B_Q_updates')


def csv(rows,path,reason=None):
    if isinstance(rows,pd.DataFrame):
        value=rows if len(rows) else pd.DataFrame([dict(status='NOT_RUN',reason=reason or 'Required stage incomplete')])
    else:
        value=rows or [dict(status='NOT_RUN',reason=reason or 'Required stage incomplete')]
    atomic_csv(value,path)


def summarize(study):
    root=study.root
    fields={'latent_recovery':'latent','A_recovery':'A_recovery','A_norm_network_ranking':'A_ranking',
        'B_recovery':'B_recovery','B_response_recovery':'B_response','Q_recovery':'Q_recovery',
        'Q_residual_covariance_diagnostics':'residual','spectral_gc_recovery':'spectral','spectral_gc_network_ranking':'GC_ranking'}
    for name,key in fields.items():
        csv([e[key] for e in study.evaluations],root/(name+'.csv'),study.reason)
    csv([v for e in study.evaluations for v in e['attribution']],root/'spectral_attribution_Q.csv',study.reason)
    csv(study.support_stability,root/'support_stability_vs_C00.csv',study.reason)
    csv(study.initialization,root/'initialization_sensitivity.csv',study.reason)
    frame=pd.DataFrame([e['row'] for e in study.evaluations])
    summary,network_summary=[],[]
    exclude={'network','replicate','n_iter','final_radius','converged','unstable_raw_final_fit','Q_floor_repeated_suspicious'}
    if len(frame):
        metrics=[key for key in frame.select_dtypes(include=[np.number]).columns if key not in exclude]
        for (cell,method),group in frame.groupby(['cell','method']):
            for metric in metrics:
                summary.append(dict(cell=cell,method=method,metric=metric,datasets=len(group),all_nine_completed=len(group)==9,
                    mean=float(group[metric].mean()),median=float(group[metric].median()),
                    sample_standard_deviation=float(group[metric].std(ddof=1)) if len(group)>1 else np.nan))
                for network,values in group.groupby('network'):
                    network_summary.append(dict(cell=cell,method=method,metric=metric,network=int(network),replicates=len(values),mean=float(values[metric].mean())))
    csv(summary,root/'cell_method_summary.csv',study.reason)
    csv(network_summary,root/STAGES[3]/'per_network_means.csv',study.reason)
    support=pd.DataFrame(study.support_rows)
    support_cells=[]
    if len(support):
        for cell,group in support.groupby('cell'):
            network=group.groupby('network')[['active_retained','active_total']].sum()
            sizes=[r for r in study.support_rows if r['cell']==cell]
            support_cells.append(dict(cell=cell,datasets=len(group),all_nine_completed=len(group)==9,
                aggregate_recall=float(group.active_retained.sum()/group.active_total.sum()),
                minimum_network_recall=float((network.active_retained/network.active_total).min()),
                precision=float(group.active_retained.sum()/group.selected_offdiag.sum()),
                mean_support_size=float(group.mean_support_size.mean()),
                median_support_size=float(np.median(np.concatenate([r['target_support_sizes'] for r in sizes]))),
                maximum_support_size=int(group.maximum_support_size.max())))
    csv(study.support_rows,root/'support_summary.csv',study.reason)
    csv(support_cells,root/STAGES[3]/'support_cell_summary.csv',study.reason)
    gp=[]
    if len(frame):
        for cell,group in frame.groupby('cell'):
            if len(group)==27 and all(len(group[group.method==m])==9 for m in METHODS):
                gp.append(dict(cell=cell,datasets=9,**gp_value(group)))
    csv(gp,root/'GP_incremental_value.csv',study.reason)
    contrasts=pd.DataFrame()
    if len(frame)==108:
        contrasts=pd.DataFrame(factorial_rows(frame))
        csv(contrasts,root/STAGES[3]/'factorial_effects_by_dataset.csv')
        means=contrasts.groupby(['method','metric','direction'],as_index=False)[['C00','C10','C01','C11','B_main_effect','Q_main_effect','BQ_interaction']].mean()
        csv(means,root/'factorial_effects.csv')
        intervals=clustered_intervals(frame,contrasts,study.config)
        csv(intervals,root/STAGES[3]/'descriptive_cluster_bootstrap.csv')
        details=[]
        for (method,metric,direction),group in contrasts.groupby(['method','metric','direction']):
            for field in ('B_main_effect','Q_main_effect','BQ_interaction'):
                details.append(dict(method=method,metric=metric,direction=direction,contrast=field,
                    mean=float(group[field].mean()),median=float(group[field].median()),sample_standard_deviation=float(group[field].std(ddof=1))))
        csv(details,root/STAGES[3]/'factorial_summary.csv')
    else:
        csv([],root/'factorial_effects.csv',study.reason or 'All four cells on all nine datasets are required')
        csv([],root/STAGES[3]/'descriptive_cluster_bootstrap.csv',study.reason or 'Full paired ablation incomplete')
    runtime=[]
    for row in study.fit_rows:
        elapsed=float(row['wall_seconds'])
        b,q=float(row.get('B_update_seconds',0.)),float(row.get('Q_update_seconds',0.))
        runtime.append({**{key:row[key] for key in ('cell','network','replicate','method','run_scope','source')},
            'fit_work_unit_wall_seconds':elapsed,'B_update_seconds':b,'Q_update_seconds':q,
            'B_update_wall_fraction':b/max(elapsed,1e-30),'Q_update_wall_fraction':q/max(elapsed,1e-30),
            'fit_numerical_wall_seconds':row['fit_numerical_wall_seconds'],'historical_fitting_time':row['source']=='historical_37G_reuse'})
    csv(runtime,root/STAGES[3]/'B_Q_runtime_fractions.csv',study.reason)
    csv([dict(cell=e['row']['cell'],method=e['row']['method'],network=e['row']['network'],replicate=e['row']['replicate'],
        source_index=i,q_hat=float(value)) for e in study.evaluations for i,value in enumerate(e['q_hat'])],root/STAGES[3]/'Q_hat_by_source.csv',study.reason)
    csv([dict(primary_status=study.status,reason=study.reason,primary_results=len(study.evaluations),required_primary_results=108,
        GP_A_ROBUST_TO_ESTIMATED_BQ=study.flags.get('GP_A_ROBUST_TO_ESTIMATED_BQ','NOT_RUN'),
        SCREEN_ROBUST_TO_ESTIMATED_BQ=study.flags.get('SCREEN_ROBUST_TO_ESTIMATED_BQ','NOT_RUN'),
        original_37G_screen_gate=study.flags.get('original_37G_screen_gate','NOT_RUN'))],root/'decision_summary.csv')
    atomic_json(study.flags or {'status':'NOT_RUN','reason':study.reason or 'Full ablation incomplete'},root/STAGES[3]/'scientific_decision.json')
    return frame,pd.DataFrame(summary),pd.DataFrame(support_cells),pd.DataFrame(gp),contrasts,pd.DataFrame(runtime)


def figures(study,tables):
    import matplotlib.pyplot as plt
    frame,summary,support,gp,contrasts,runtime=tables
    primary_fits=pd.DataFrame([r for r in study.fit_rows if r['run_scope'] in ('primary','regression','historical')])
    metrics={'four_cell_active_A_RMSE':'active_RMSE','four_cell_zero_A_RMSE':'zero_RMSE','four_cell_lag_shape':'active_lag_shape_error',
        'four_cell_latent_correlation':'global_correlation','four_cell_A_AUPRC':'A_norm_AUPRC',
        'four_cell_spectral_GC_NRMSE':'active_spectral_gc_NRMSE','four_cell_GC_AUPRC':'GC_AUPRC',
        'B_relative_error':'B_relative_error','B_response_NMSE':'B_response_NMSE','Q_relative_error':'Q_diag_relative_error','Q_offdiag_residual_energy':'rho_off'}
    for name in FIGURES:
        fig,ax=plt.subplots(figsize=(8,4.5))
        drawn=False
        if name in metrics and len(frame):
            key=metrics[name]
            for index,method in enumerate(METHODS):
                means=frame[frame.method==method].groupby('cell')[key].mean().reindex(CELLS)
                ax.bar(np.arange(4)+(index-1)*.25,means,.25,label=method)
            ax.set_xticks(range(4),[CELL_CODES[c] for c in CELLS])
            ax.set_ylabel(key)
            ax.legend(fontsize=8)
            drawn=True
        elif name=='Q_hat_distribution' and study.evaluations:
            values=[np.concatenate([e['q_hat'] for e in study.evaluations if e['row']['cell']==c and e['row']['method']=='G2_TDC_025'])
                    for c in CELLS if any(e['row']['cell']==c and e['row']['method']=='G2_TDC_025' for e in study.evaluations)]
            labels=[CELL_CODES[c] for c in CELLS if any(e['row']['cell']==c and e['row']['method']=='G2_TDC_025' for e in study.evaluations)]
            ax.boxplot(values,tick_labels=labels)
            ax.axhline(.5,color='black',linestyle='--')
            ax.set_ylabel('G2 source variance estimates; descriptive distribution')
            drawn=True
        elif name=='screen_recall_four_cells' and len(support):
            values=support.set_index('cell').aggregate_recall.reindex(CELLS)
            ax.bar(range(4),values)
            ax.set_xticks(range(4),[CELL_CODES[c] for c in CELLS])
            ax.axhline(.90,color='black',linestyle='--')
            ax.set_ylim(0,1.03)
            drawn=True
        elif name=='support_Jaccard_vs_C00' and study.support_stability:
            values=pd.DataFrame(study.support_stability).groupby('cell').support_Jaccard.mean().reindex(CELLS)
            ax.bar(range(4),values)
            ax.set_xticks(range(4),[CELL_CODES[c] for c in CELLS])
            ax.set_ylim(0,1.03)
            drawn=True
        elif name.startswith('factorial_effects_') and len(contrasts):
            chosen=['spectral_GC_NRMSE'] if name.endswith('spectral') else ['active_A_RMSE','zero_A_RMSE','lag_shape_error']
            means=contrasts[(contrasts.method=='G2_TDC_025')&contrasts.metric.isin(chosen)].groupby('metric')[['B_main_effect','Q_main_effect','BQ_interaction']].mean()
            for index,key in enumerate(means.columns):
                ax.bar(np.arange(len(means))+(index-1)*.25,means[key],.25,label=key)
            ax.set_xticks(range(len(means)),means.index)
            ax.axhline(0,color='black',linewidth=.8)
            ax.legend(fontsize=8)
            drawn=True
        elif name=='GP_incremental_benefit_by_cell' and len(gp):
            for index,key in enumerate(('active_improvement','lag_improvement','spectral_improvement')):
                values=gp.set_index('cell')[key].reindex(CELLS)*100
                ax.bar(np.arange(4)+(index-1)*.25,values,.25,label=key)
            ax.set_xticks(range(4),[CELL_CODES[c] for c in CELLS])
            ax.set_ylabel('G2 improvement over IND-HARD (%)')
            ax.legend(fontsize=8)
            drawn=True
        elif name=='runtime_by_cell_method' and len(primary_fits):
            for index,method in enumerate(METHODS):
                values=primary_fits[primary_fits.method==method].groupby('cell').fit_numerical_wall_seconds.mean().reindex(CELLS)
                ax.bar(np.arange(4)+(index-1)*.25,values,.25,label=method)
            ax.set_xticks(range(4),[CELL_CODES[c] for c in CELLS])
            ax.set_ylabel('Numerical fitting seconds; reused C00 time is historical')
            ax.legend(fontsize=8)
            drawn=True
        elif name=='runtime_fraction_B_Q_updates' and len(runtime):
            means=runtime[runtime.run_scope.isin(['primary','regression','historical'])].groupby('cell')[['B_update_wall_fraction','Q_update_wall_fraction']].mean().reindex(CELLS)*100
            ax.bar(np.arange(4)-.15,means.B_update_wall_fraction,.3,label='B')
            ax.bar(np.arange(4)+.15,means.Q_update_wall_fraction,.3,label='Q')
            ax.set_xticks(range(4),[CELL_CODES[c] for c in CELLS])
            ax.set_ylabel('Fraction of measured fit work-unit wall (%)')
            ax.legend()
            drawn=True
        if not drawn:
            ax.text(.5,.5,'NOT RUN: required stage incomplete',ha='center',va='center',transform=ax.transAxes)
            ax.set_axis_off()
        partial=' — partial available results' if len(frame)!=108 else ''
        ax.set_title(name.replace('_',' ')+partial,fontsize=10)
        fig.tight_layout()
        path=study.root/'plots'/(name+'.png')
        temporary=path.with_name(path.stem+'.tmp.png')
        fig.savefig(temporary,dpi=150)
        plt.close(fig)
        _commit(temporary,path)


def execution_report(study,tables):
    frame,summary,support,gp,contrasts,runtime=tables
    complete=len(frame)==108
    lines=['# Experiment 38A execution report','',f'Primary status: **{study.status}**.','',
        study.reason or 'All requested stages reached the configured stopping point.','',
        f'Primary evaluated results: {len(frame)}/108. Completed newly fitted work units: {len(study.completed)}/90.',
        'This is a paired nuisance-parameter robustness audit on previously used 37G confirmation data.',
        'The nine exact datasets, geometry, kernel and screen were reused with SHA256 checks. No observation or latent trajectory was regenerated.',
        'C00 uses the exact historical update order. Estimated cells use A/ARD → B → diagonal Q → stability. All applicable convergence changes use 1e-4.',
        'Every estimated-B fit starts at zero, including restricted refits. Every primary estimated-Q fit starts at 0.5I. N_eff=999 transitions.',
        'The Q update includes latent state covariance and lag-one covariance, with the exact point-A/B formula and no added q(A) uncertainty term.',
        'All support sets are committed before their truth-based audit. IND-HARD and G2 share support and A/alpha warm starts within each cell.',
        'All reported inference is point estimation. The 5000 network-cluster resamples give descriptive metric intervals, not model-parameter uncertainty.',
        'Q source heterogeneity uses population SD (ddof=0); across-dataset summaries use sample SD (ddof=1).',
        'A repeated Q floor flag means activation in at least two iterations. Off-diagonal expected residual covariance is diagnostic and never fed back.',
        'C00 rows identify historical reuse explicitly. Its historical fitting time is excluded from current-run resource totals; cost ratios against reused times are descriptive.',
        'The one fresh C00 regression dataset offers a same-implementation runtime reference. B/Q timer fractions measure their direct extra work.', '']
    questions=[
        ('Does estimating B alone materially degrade GP-A?',f"B-only remains within the fixed absolute limits: {study.flags.get('B_only_close_to_C00')}"),
        ('Does estimating diagonal Q alone materially degrade GP-A?',f"Q-only remains within the fixed absolute limits: {study.flags.get('Q_only_close_to_C00')}"),
        ('Is there a non-additive interaction?', 'Dataset-first B, Q and B×Q contrasts are in factorial_effects.csv and stage_3_aggregation/factorial_effects_by_dataset.csv.'),
        ('Does GP structure still help when both are estimated?', next((f"C11 GP_INCREMENTAL_VALUE={r['GP_INCREMENTAL_VALUE']}; active={r['active_improvement']:.4%}, lag={r['lag_improvement']:.4%}, spectral={r['spectral_improvement']:.4%}, null ratio={r['null_ratio']:.6g}." for r in gp.to_dict('records') if r['cell']=='BEST_QEST'),'C11 comparison unavailable.' )),
        ('How accurately is B estimated?', 'B coefficient, per-lag and response metrics are in B_recovery.csv and B_response_recovery.csv.'),
        ('How accurately is diagonal Q estimated?', 'Q diagonal error and CV_Q are in Q_recovery.csv; each source estimate is in stage_3_aggregation/Q_hat_by_source.csv.'),
        ('Is residual off-diagonal structure substantial?', 'rho_off and covariance/correlation magnitudes are in Q_residual_covariance_diagnostics.csv; no dense-Q adjustment was made.'),
        ('Does A or Q cause spectral-GC error?', 'spectral_attribution_Q.csv compares production (Ahat,Qhat), A-only (Ahat,Qtrue) and Q-only (Atrue,Qhat) without refitting.'),
        ('Does nuisance estimation disturb screening?', f"C11 recall={study.flags.get('screen_aggregate_recall')}; minimum network recall={study.flags.get('screen_minimum_network_recall')}; robust={study.flags.get('SCREEN_ROBUST_TO_ESTIMATED_BQ')}. Score correlations and support overlap are in support_stability_vs_C00.csv."),
        ('What is the computational cost?', 'resources and stage_3_aggregation/B_Q_runtime_fractions.csv separate Kalman/RTS, moments, A, alpha, B, Q, objective and convergence work.')]
    for index,(question,answer) in enumerate(questions,1):
        lines.extend([f'## {index}. {question}','',answer if complete else 'NOT ASSESSED for the complete ablation: '+(study.reason or 'the requested stage was not reached')+'. Available partial tables are explicitly labeled.',''])
    if complete:
        primary=frame[(frame.cell=='BEST_QEST')&(frame.method=='G2_TDC_025')]
        gp_means=frame[frame.method=='G2_TDC_025'].groupby('cell').mean(numeric_only=True)
        c11=primary.mean(numeric_only=True)
        hard=frame[(frame.cell=='BEST_QEST')&(frame.method=='IND-HARD-REFIT')].mean(numeric_only=True)
        dense=frame[(frame.cell=='BEST_QEST')&(frame.method=='IND-DENSE')].mean(numeric_only=True)
        lines.extend(['## Quantitative answers',''])
        for cell,label in (('BEST_QKNOWN','B-only'),('BKNOWN_QEST','Q-only'),('BEST_QEST','B+Q')):
            row,base=gp_means.loc[cell],gp_means.loc['BKNOWN_QKNOWN']
            lines.append(f"{label} G2 versus C00: active RMSE ratio {row.active_RMSE/base.active_RMSE:.6g}; lag-shape ratio {row.active_lag_shape_error/base.active_lag_shape_error:.6g}; spectral NRMSE ratio {row.active_spectral_gc_NRMSE/base.active_spectral_gc_NRMSE:.6g}; latent-correlation difference {row.global_correlation-base.global_correlation:.6g}.")
        for reference,label in ((hard,'IND-HARD'),(dense,'IND-DENSE')):
            lines.append(f"Within C11, G2 versus {label}: active RMSE improvement {1-c11.active_RMSE/reference.active_RMSE:.4%}; lag-shape improvement {1-c11.active_lag_shape_error/reference.active_lag_shape_error:.4%}; spectral NRMSE improvement {1-c11.active_spectral_gc_NRMSE/reference.active_spectral_gc_NRMSE:.4%}.")
        selected=contrasts[(contrasts.method=='G2_TDC_025')&contrasts.metric.isin(['active_A_RMSE','spectral_GC_NRMSE','latent_correlation'])]
        for metric,group in selected.groupby('metric'):
            lines.append(f"G2 {metric}: B effect {group.B_main_effect.mean():.8g}; Q effect {group.Q_main_effect.mean():.8g}; interaction {group.BQ_interaction.mean():.8g}.")
        attribution=pd.DataFrame([r for e in study.evaluations for r in e['attribution']])
        values=attribution[(attribution.cell=='BEST_QEST')&(attribution.method=='G2_TDC_025')].groupby('spectral_variant').active_spectral_gc_NRMSE.mean()
        for variant,value in values.items():
            lines.append(f'C11 G2 {variant} mean spectral NRMSE: {value:.8g}.')
        residual=pd.DataFrame([e['residual'] for e in study.evaluations])
        r=residual[(residual.cell=='BEST_QEST')&(residual.method=='G2_TDC_025')].mean(numeric_only=True)
        lines.append(f'C11 G2 expected residual covariance: mean rho_off {r.rho_off:.8g}; mean maximum absolute residual correlation {r.max_abs_offdiag_correlation:.8g}.')
        if len(runtime):
            actual=runtime[(runtime.cell=='BEST_QEST')&(runtime.run_scope=='primary')]
            lines.append(f"C11 direct nuisance-update fractions of fit work-unit wall: B {actual.B_update_wall_fraction.mean():.6%}; Q {actual.Q_update_wall_fraction.mean():.6%}.")
        lines.append('')
        for key in ('active_RMSE','zero_RMSE','active_lag_shape_error','global_correlation','smoothed_state_MSE',
                    'active_spectral_gc_NRMSE','A_norm_AUPRC','GC_AUPRC','B_relative_error','B_response_NMSE','Q_diag_relative_error','CV_Q','rho_off'):
            lines.append(f'- C11 G2 mean {key}: {primary[key].mean():.10g}')
        lines.append('')
    if study.initialization:
        passed=all(r.get('initialization_robust',False) for r in study.initialization)
        lines.extend([f'Initialization robustness across both extra starts and all three methods: **{passed}**. Primary fits were never replaced.',''])
    actions={
        'GP_A_ROBUST_TO_ESTIMATED_BQ':'Proceed to Experiment 38B: replace free q=20 B coefficients with a low-dimensional TRF temporal basis while keeping the validated GP-A prior and diagonal-Q estimation frozen.',
        'GP_A_DEGRADATION_PRIMARILY_FROM_B_ESTIMATION':'Develop the low-dimensional TRF basis for B before any UQ integration.',
        'GP_A_DEGRADATION_PRIMARILY_FROM_Q_ESTIMATION':'Investigate diagonal-Q stabilization/priors separately before extending q.',
        'ESTIMATED_NUISANCE_DISRUPTS_A_SCREENING':'Diagnose nuisance-sensitive A screening before changing the B lag model.',
        'GP_INCREMENTAL_VALUE_LOST_WITH_ESTIMATED_NUISANCE':'Investigate why estimated nuisance parameters change the conditional value of cross-lag GP structure before adding long-lag B.'}
    if complete:
        action=actions.get(study.status,'Diagnose the paired B/Q interaction and mixed degradation before extending the model.')
    else:
        action='Resolve the recorded numerical/regression stop before making a scientific recommendation for 38B.' if study.reason else 'Complete the remaining frozen 38A stages before selecting the next scientific experiment.'
    lines.extend(['## Next action','',action,'',
        'Experiment 38A isolates the effects of estimating the exogenous response B and diagonal process covariance Q on the validated GP-structured lag prior for A, and determines whether the GP advantage survives when both nuisance parameters are inferred from latent MEG data.'])
    path=study.root/'execution_report.md'
    temporary=path.with_suffix('.md.tmp')
    temporary.write_text('\n'.join(lines)+'\n',encoding='utf8')
    _commit(temporary,path)


def finish(study,resources):
    study.save()
    tables=summarize(study)
    figures(study,tables)
    execution_report(study,tables)
    for name in TABLES+RESOURCE_TABLES:
        if not (study.root/(name+'.csv')).exists():
            csv([],study.root/(name+'.csv'),study.reason)
    required=[study.root/(name+'.csv') for name in TABLES+RESOURCE_TABLES]
    required += [study.root/'plots'/(name+'.png') for name in FIGURES]
    required += [study.root/name for name in ('experiment_config.json','historical_input_hashes.json','data_manifest.csv',
        'input_integrity.json','frozen_screen_rule.json','frozen_kernel.json','source_manifest.csv','progress_status.json','execution_report.md')]
    for path in required:
        if not path.exists() or not path.stat().st_size:
            raise RuntimeError('Required 38A output missing: '+str(path))
    atomic_json(dict(passed=True,all_primary_results_completed=len(study.evaluations)==108,
        files=[dict(path=str(path),SHA256=file_hash(path)) for path in required]),study.root/'output_integrity.json')
