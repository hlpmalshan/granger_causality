"""Paired network-cluster evidence and diagnostic native coverage, never p-values."""
import json
import numpy as np
import pandas as pd
from src.stats.intg38_support import cases,key,M0,M1
from src.utils.qshrink38_io import unit,atomic_csv,atomic_json

METRICS=['A_all_RMSE','A_active_RMSE','A_zero_RMSE','A_self_RMSE','A_cross_RMSE','A_relative_error',
    'active_edge_lag_vector_RMSE','active_lag_shape_error','A_alpha_AUPRC','A_alpha_AUROC','A_norm_AUPRC','A_norm_AUROC',
    'TPR_at_FPR_0p05','Precision_at_FPR_0p05','Theta_RMSE','B_RMSE','B_relative_error','B_correlation',
    'B_lag_curve_NRMSE','B_peak_lag_error','H_u_NRMSE','H_u_correlation','H_u_peak_time_error',
    'H_u_integrated_energy_relative_error','Q_RMSE','Q_relative_error','Q_min','Q_median','Q_max',
    'Q_min_over_median','Q_CV','trace_Q','Q_floor_count','state_MSE','state_NRMSE','state_global_corr',
    'state_source_corr_median','state_source_corr_q10','state_source_corr_min',
    'GC_NRMSE','GC_AUPRC','GC_AUROC','GC_AONLY_NRMSE','GC_AONLY_AUPRC','GC_AONLY_AUROC',
    'GC_ENDTOEND_NRMSE','GC_ENDTOEND_AUPRC','GC_ENDTOEND_AUROC',
    'active_spectral_gc_NRMSE','integrated_gc_RMSE','peak_gc_RMSE','mean_curve_correlation','mean_peak_frequency_error',
    'A_coverage_95_all','A_coverage_95_active','A_coverage_95_zero','A_coverage_95_self','A_coverage_95_cross',
    'z_error_SD_all','z_error_SD_active','z_error_SD_zero','z_error_SD_self','z_error_SD_cross',
    'z_error_mean_all','z_error_mean_active','A_interval_width_all_mean','A_interval_width_active_mean',
    'A_interval_width_zero_mean','A_interval_width_self_mean','A_interval_width_all_median','A_interval_width_active_median',
    'A_group_coverage_95_all','A_group_coverage_95_active','A_group_coverage_95_zero',
    'A_group_mahalanobis_mean_active','A_group_mahalanobis_median_active','observed_log_likelihood']
GAPS={'A_active':'A_active_RMSE','A_self':'A_self_RMSE','B':'B_RMSE','Hu':'H_u_NRMSE',
      'GC_AUPRC':'GC_AUPRC','GC_NRMSE':'GC_NRMSE'}


def gap(b,g,t,higher=False):
    denominator=(t-b) if higher else (b-t)
    tolerance=64*np.finfo(float).eps*max(1.,abs(b),abs(t))
    if not np.isfinite([b,g,t]).all() or abs(denominator)<=tolerance:
        return np.nan,False
    return ((g-b) if higher else (b-g))/denominator,bool(denominator>tolerance)


def coverage_tag(b,g):
    if g['A_coverage_95_active']<.50 and g['z_error_SD_active']>2:
        return 'SEVERELY_UNDERDISPERSED'
    change=g['A_coverage_95_active']-b['A_coverage_95_active']
    return 'IMPROVED' if change>=.02 else 'WORSE' if change<=-.02 else 'SIMILAR'


def decisions(frame,cluster,complete):
    outcomes=[]; details=[]
    for rho in (0.,.95):
        f=frame[frame.rho_u==rho]; by={method:v for method,v in f.groupby('method')}
        if M0 not in by or M1 not in by or len(by[M1])!=9:
            outcomes.append(dict(rho_u=rho,result='INCONCLUSIVE',technical=False,compensation=False,material=False,supported=False))
            continue
        b,g,t=[by[label].mean(numeric_only=True) for label in (M0,M1,'TP_POSTERIOR_MOMENTS')]
        gp=by[M1]
        technical=bool(gp.converged.sum()>=8 and gp.native_covariance_finite.all() and
            (gp.final_radius<1).all() and np.isfinite(gp[['GC_NRMSE','GC_AUPRC']]).all().all() and
            not gp.failure_labels.fillna('').str.contains('Q_COLLAPSE').any())
        compensation=bool(g.B_RMSE<=1.10*b.B_RMSE and g.H_u_NRMSE<=1.10*b.H_u_NRMSE and
            g.GC_AUPRC>=b.GC_AUPRC-.02 and g.state_MSE<=1.05*b.state_MSE)
        benefits={}
        for metric in ('A_active_RMSE','A_self_RMSE','GC_NRMSE','GC_AUPRC'):
            higher=metric=='GC_AUPRC'
            value=(g[metric]-b[metric]) if higher else (1-g[metric]/b[metric])
            c=cluster[cluster.rho_u==rho].pivot(index='network_seed',columns='method',values=metric)
            consistent=bool(len(c)==3 and (((c[M1]-c[M0])>0) if higher else ((c[M0]-c[M1])>0)).all())
            benefits[metric]=bool(value>=(.05 if higher else .10) and consistent)
            details.append(dict(rho_u=rho,item=metric,effect=float(value),all_network_directions=consistent,
                materially_improved=benefits[metric]))
        fractions={}; valid={}
        for name,metric in GAPS.items():
            fractions[name],valid[name]=gap(b[metric],g[metric],t[metric],metric=='GC_AUPRC')
        closed=any(valid[k] and fractions[k]>=.30 for k in ('A_active','A_self','GC_AUPRC'))
        material=any(benefits.values()); supported=bool(technical and compensation and material and closed)
        result='INTEGRATED_STRUCTURE_DESTABILIZES_EM' if not technical or not compensation else (
            'INTEGRATED_STRUCTURED_ESTIMATOR_SUPPORTED' if supported else 'INTEGRATED_ESTIMATOR_PARTIAL_SUCCESS' if material
            else 'INTEGRATED_STRUCTURE_NO_MATERIAL_GAIN')
        outcomes.append(dict(rho_u=rho,result=result,technical=technical,compensation=compensation,material=material,supported=supported,
            coverage_effect=coverage_tag(b,g),strong_gap=any(valid[k] and fractions[k]>=.50 for k in ('A_active','A_self','GC_AUPRC')),
            offdiagonal_gain_self_limiting=bool(benefits['A_active_RMSE'] and not benefits['A_self_RMSE']),
            **{'gap_closed_'+k:v for k,v in fractions.items()},
            **{'baseline_'+k:float(b[k]) for k in ('A_active_RMSE','A_self_RMSE','GC_AUPRC')},
            **{'integrated_'+k:float(g[k]) for k in ('A_active_RMSE','A_self_RMSE','GC_AUPRC')}))
    if not complete:
        diagnosis='INCONCLUSIVE'
    elif any(not r['technical'] or not r['compensation'] for r in outcomes):
        diagnosis='INTEGRATED_STRUCTURE_DESTABILIZES_EM'
    elif all(r['supported'] for r in outcomes):
        diagnosis='INTEGRATED_STRUCTURED_ESTIMATOR_SUPPORTED'
    elif any(r['material'] for r in outcomes):
        diagnosis='INTEGRATED_ESTIMATOR_PARTIAL_SUCCESS'
    else:
        diagnosis='INTEGRATED_STRUCTURE_NO_MATERIAL_GAIN'
    return diagnosis,outcomes,details


def save_results(root,config,digest,status,reason=None,plots=False):
    records=[]; coefficients=[]; groups=[]; trajectories=[]; costs=[]
    completed=0
    for n,rep,rho in cases():
        k=key(n,rep,rho)
        for prefix in ('ORACLE_','TP_','IND_','GP_'):
            name=prefix+k; value=unit(root,digest,name)
            if value is None:
                continue
            meta=value['meta']; row={**value['row'],**meta}
            records.append(row)
            if prefix=='GP_':
                completed+=bool(value['completed'])
            coefficients.extend({**meta,**r} for r in value.get('coverage',[]))
            groups.extend({**meta,**r} for r in value.get('group_coverage',[]))
            diagnostics={r['iteration']:r for r in value.get('checkpoint_metrics',[])}
            history={r['iteration']:r for r in value.get('history',[])}
            for iteration in sorted(set(diagnostics)|set(history)):
                trajectories.append({**meta,**history.get(iteration,{}),**diagnostics.get(iteration,{}),'iteration':iteration})
            cost=root/'logs'/(name+'_cost.json')
            costs.append({**meta,**(json.loads(cost.read_text()) if cost.exists() else dict(wall_seconds=0.,CPU_seconds=0.,resource_status='HISTORICAL_REUSE'))})
    frame=pd.DataFrame(records)
    atomic_csv(records if records else pd.DataFrame(columns=['network_seed','replicate','rho_u','method']),root/'per_run_metrics.csv')
    for name,rows in (('coverage_diagnostics',coefficients),('group_coverage_diagnostics',groups),
                      ('fixed_point_trajectory',trajectories),('runtime_summary',costs)):
        atomic_csv(rows if rows else pd.DataFrame(columns=['network_seed','replicate','rho_u','method']),root/(name+'.csv'))
    complete=completed==18 and len(records)==72
    atomic_json(dict(completed_GP_fits=completed,required_GP_fits=18,historical_rows=len(records)-completed),root/'progress_status.json')
    if frame.empty:
        atomic_csv([dict(item='OVERALL_38E_DIAGNOSIS',result='INCONCLUSIVE',status=status,reason=reason)],root/'decision_summary.csv')
        return 'INCONCLUSIVE'
    metrics=[k for k in METRICS if k in frame]
    cluster=frame.groupby(['rho_u','network_seed','method'],as_index=False)[metrics].mean()
    summary=frame.groupby(['rho_u','method'],as_index=False)[metrics].mean()
    counts=frame.groupby(['rho_u','method'],as_index=False).agg(n_total=('method','size'),n_converged=('converged','sum'))
    summary=summary.merge(counts,on=['rho_u','method'])
    atomic_csv(cluster,root/'network_cluster_summary.csv')
    paired_clusters=[]
    for (rho,network),f in cluster.groupby(['rho_u','network_seed']):
        f=f.set_index('method')
        if M0 in f.index and M1 in f.index:
            paired_clusters.append(dict(rho_u=rho,network_seed=network,
                **{'delta_'+k:float(f.loc[M1,k]-f.loc[M0,k]) for k in metrics}))
    atomic_csv(paired_clusters if paired_clusters else pd.DataFrame(columns=['rho_u','network_seed']),root/'paired_network_cluster_contrasts.csv')
    for filename,prefixes in [('parameter_recovery_summary',('A_','active_','B_','Theta_','H_u_','TPR_','Precision_')),
        ('state_recovery_summary',('state_',)),('q_recovery_summary',('Q_','trace_')),('gc_recovery_summary',('GC_',))]:
        columns=['rho_u','method']+[k for k in metrics if k.startswith(prefixes)]
        atomic_csv(summary[columns],root/(filename+'.csv'))
    conv=[k for k in ('network_seed','replicate','rho_u','method','converged','iterations','runtime_seconds','final_radius',
        'failure_labels','A_relative_change','alpha_relative_change','B_relative_change','Q_relative_change','observed_log_likelihood_relative_change') if k in frame]
    atomic_csv(frame[conv],root/'convergence_summary.csv')
    contrasts=[]; gaps=[]
    for ids,f in frame.groupby(['network_seed','replicate','rho_u']):
        f=f.set_index('method')
        if not all(label in f.index for label in (M0,M1,'TP_POSTERIOR_MOMENTS')):
            continue
        b,g,t=[f.loc[label] for label in (M0,M1,'TP_POSTERIOR_MOMENTS')]
        meta=dict(network_seed=ids[0],replicate=ids[1],rho_u=ids[2],data_seed=ids[0],method=M1)
        aliases={'A_active_RMSE':'A_active_RMSE','A_self_RMSE':'A_self_RMSE','B_RMSE':'B_RMSE','Hu_NRMSE':'H_u_NRMSE',
            'state_MSE':'state_MSE','GC_AUPRC':'GC_AUPRC','GC_NRMSE':'GC_NRMSE','A_coverage_active':'A_coverage_95_active',
            'A_coverage_self':'A_coverage_95_self','A_group_coverage_active':'A_group_coverage_95_active','z_error_SD_active':'z_error_SD_active'}
        contrasts.append({**meta,**{k+'_GP_minus_baseline':g[k]-b[k] for k in metrics},
            **{'delta_'+k:g[v]-b[v] for k,v in aliases.items()},
            'native_coverage_effect':coverage_tag(b,g),
            'active_interval_width_ratio':g.A_interval_width_active_mean/b.A_interval_width_active_mean,
            'active_interval_width_shrunk_10pct':bool(g.A_interval_width_active_mean<=.9*b.A_interval_width_active_mean)})
        entry=dict(meta,aggregation='paired observation; unclipped')
        for label,metric in GAPS.items():
            fraction,credible=gap(b[metric],g[metric],t[metric],metric=='GC_AUPRC')
            entry['gap_closed_'+label]=fraction; entry['ceiling_better_'+label]=credible
        gaps.append(entry)
    diagnosis,outcomes,details=decisions(frame,cluster,complete)
    for r in outcomes:
        gaps.append({**r,'method':M1,'aggregation':'ratio of rho group means; unclipped'})
        for label in GAPS:
            summary.loc[(summary.rho_u==r['rho_u'])&(summary.method==M1),'gap_closed_'+label]=r.get('gap_closed_'+label,np.nan)
    atomic_csv(summary,root/'rho_group_summary.csv')
    atomic_csv(contrasts if contrasts else pd.DataFrame(columns=['network_seed','replicate','rho_u']),root/'paired_integrated_contrasts.csv')
    atomic_csv(gaps,root/'gap_closure_summary.csv')
    decision=[dict(item='TECHNICAL_VALIDITY',result=bool(complete and all(r['technical'] for r in outcomes))),
        dict(item='GP_INTEGRATION_CONVERGENCE',result=bool(complete and all(
            len(frame[(frame.method==M1)&(frame.rho_u==rho)&frame.converged])>=8 for rho in (0.,.95)))),
        dict(item='GP_INTEGRATION_STABILITY',result=bool(complete and (frame[frame.method==M1].final_radius<1).all()))]
    effects={'A_ACTIVE_RECOVERY_EFFECT':'A_active_RMSE','A_SELF_RECOVERY_EFFECT':'A_self_RMSE','B_RECOVERY_EFFECT':'B_RMSE',
        'HU_RECOVERY_EFFECT':'H_u_NRMSE','GC_RECOVERY_EFFECT':'GC_NRMSE','LATENT_STATE_EFFECT':'state_MSE','Q_EFFECT':'Q_RMSE',
        'A_NATIVE_COVERAGE_EFFECT':'A_coverage_95_all','A_ACTIVE_NATIVE_COVERAGE_EFFECT':'A_coverage_95_active',
        'A_SELF_NATIVE_COVERAGE_EFFECT':'A_coverage_95_self','A_GROUP_NATIVE_COVERAGE_EFFECT':'A_group_coverage_95_active'}
    for label,metric in effects.items():
        for rho in (0.,.95):
            f=summary[summary.rho_u==rho].set_index('method')
            delta=float(f.loc[M1,metric]-f.loc[M0,metric]) if M1 in f.index and M0 in f.index else np.nan
            decision.append(dict(item=label,rho_u=rho,result=delta,definition='GP minus baseline'))
    for r in outcomes:
        decision.append(dict(item='RHO0_RESULT' if r['rho_u']==0 else 'RHO095_RESULT',result=r['result'],rho_u=r['rho_u']))
        for label in ('A_active','A_self','GC_AUPRC'):
            decision.append(dict(item='GAP_CLOSED_'+label.upper(),rho_u=r['rho_u'],result=r.get('gap_closed_'+label,np.nan)))
    decision.append(dict(item='OVERALL_38E_DIAGNOSIS',result=diagnosis,status=status,reason=reason))
    atomic_csv(decision,root/'decision_summary.csv'); atomic_csv(details if details else pd.DataFrame(columns=['rho_u','item']),root/'material_benefit_details.csv')
    atomic_json(dict(overall_diagnosis=diagnosis,rho_results=outcomes,complete_evidence=complete),root/'decision_details.json')
    report(root,summary,outcomes,diagnosis,complete,status,reason)
    if plots:
        figures(root,summary,pd.DataFrame(trajectories))
    return diagnosis


def report(root,summary,outcomes,diagnosis,complete,status,reason):
    lines=['# Experiment 38E',f'Execution: {status}. Diagnosis: {diagnosis}.',
        'The sole estimator change is the frozen GP kernel on off-diagonal A lag groups. Self precision remains 1e-4. '
        'Theta is point-estimated; A covariance remains the native conditional covariance. Q_FIX_010 is a provisional covariance stabilizer.',
        'The 9 observations per rho share trajectories within each of 3 networks. Comparisons are descriptive paired means and network-cluster means; no independent-replicate p-values.',
        'GC aliases and ceiling fractions use END_TO_END throughout. AONLY is saved separately. Coverage is NATIVE_POSTERIOR_DIAGNOSTIC_ONLY.',
        'Native covariance comes from the last A update, before the final Q update and E-step; no covariance inflation or recalibration is applied.',
        'Baseline traces reuse historical metric checkpoints and pinned model snapshots. Missing historical state/Q/Hu diagnostics remain NA; baseline initial GC is unavailable. GP sparse GC uses 20 as the nearest 10-iteration checkpoint to 25.',
        'Optional posterior-moment distances are skipped. References use historical oracle and true-parameter posterior-moment fits, never new candidate estimators.']
    if reason:
        lines.append('Stop reason: '+reason)
    questions=[('Q1: Does integration improve A recovery?',['A_active_RMSE','A_cross_RMSE','A_all_RMSE']),
        ('Q2: Does self dynamics improve?',['A_self_RMSE']),('Q3: Does GC improve?',['GC_NRMSE','GC_AUPRC','GC_AONLY_NRMSE']),
        ('Q4: Is B and total response recovery preserved?',['B_RMSE','H_u_NRMSE']),
        ('Q5: Does the fixed point approach the TP ceiling?',['A_active_RMSE','A_self_RMSE','GC_NRMSE']),
        ('Q6: How much baseline-to-ceiling gap closes?',[]),('Q7: Is benefit retained at both rho values?',[]),
        ('Q8: What happens to native coverage?',['A_coverage_95_active','A_coverage_95_self','A_coverage_95_zero','z_error_SD_active','A_interval_width_active_mean']),
        ('Q9: Does improved point recovery accompany overconfidence?',['A_group_coverage_95_active','A_group_mahalanobis_mean_active']),
        ('Q10: Is scale validation justified?',[])]
    for question,metrics in questions:
        lines.append('\n## '+question)
        if not complete:
            lines.append('Unassessed: all 18 GP fits must finish before drawing the integrated-estimator conclusion.')
        if metrics:
            columns=['rho_u','method']+[k for k in metrics if k in summary]
            lines.append('```csv\n'+summary[columns].to_csv(index=False).strip()+'\n```')
        elif question.startswith('Q6'):
            lines.append('See gap_closure_summary.csv for paired fractions and ratio-of-group-means fractions. Values are unclipped; unreliable zero denominators are NA and negative ceiling gaps are flagged.')
        elif question.startswith('Q7'):
            lines.extend(f"rho={r['rho_u']}: {r['result']}" for r in outcomes)
        elif question.startswith('Q10'):
            lines.append('Eligible for a separate frozen-estimator scale validation; native UQ remains unresolved.' if diagnosis=='INTEGRATED_STRUCTURED_ESTIMATOR_SUPPORTED' else
                'Scale readiness is not established. Do not scale automatically inside 38E.')
    if complete:
        for r in outcomes:
            lines.append(f"rho={r['rho_u']}: native coverage {r.get('coverage_effect')}; strong gap closure {r.get('strong_gap')}; compensation preserved {r['compensation']}.")
            if r.get('offdiagonal_gain_self_limiting'):
                lines.append('OFFDIAGONAL_GP_GAIN_CONFIRMED_SELF_DYNAMICS_REMAIN_LIMITING')
            f=summary[summary.rho_u==r['rho_u']].set_index('method'); b,g=f.loc[M0],f.loc[M1]
            if g.A_active_RMSE<=.9*b.A_active_RMSE:
                if g.A_coverage_95_active<=b.A_coverage_95_active-.02 and g.A_interval_width_active_mean<=.9*b.A_interval_width_active_mean:
                    lines.append('POINT_ESTIMATION_IMPROVED_BUT_NATIVE_POSTERIOR_MORE_OVERCONFIDENT')
                elif g.A_coverage_95_active>=b.A_coverage_95_active+.02:
                    lines.append('POINT_ESTIMATION_AND_NATIVE_CALIBRATION_BOTH_IMPROVED')
                else:
                    lines.append('POINT_ESTIMATION_IMPROVED_UQ_STILL_UNRESOLVED')
        lines.append('Below-nominal native coverage does not disqualify an improved point estimator. Center improvement and covariance calibration must be assessed separately.')
    lines.append('\n## Sensor likelihood and causal recovery\n\nHigher sensor likelihood alone cannot establish causal recovery. Compare the following paired condition means:')
    columns=['rho_u','method','observed_log_likelihood','A_active_RMSE','A_self_RMSE','GC_AUPRC','GC_NRMSE']
    lines.append('```csv\n'+summary[[k for k in columns if k in summary]].to_csv(index=False).strip()+'\n```')
    (root/'scientific_report.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')


def figures(root,summary,trajectory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=root/'plots'; folder.mkdir(exist_ok=True)
    metrics=['A_active_RMSE','A_self_RMSE','B_RMSE','H_u_NRMSE','Q_RMSE','state_MSE','GC_NRMSE','GC_AUPRC',
        'A_cross_RMSE','A_coverage_95_active','A_coverage_95_self','A_coverage_95_zero','z_error_SD_active',
        'A_interval_width_active_mean','A_group_coverage_95_active','active_lag_shape_error']
    names={'active_lag_shape_error':'A_lag_shape_error','H_u_NRMSE':'Hu_NRMSE',
        'A_coverage_95_active':'A_active_coverage','A_coverage_95_self':'A_self_coverage',
        'A_coverage_95_zero':'A_zero_coverage','A_group_coverage_95_active':'A_group_active_coverage',
        'A_interval_width_active_mean':'interval_width_active'}
    for metric in metrics:
        if metric not in summary:
            continue
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for ax,rho in zip(axes,(0.,.95)):
            f=summary[summary.rho_u==rho]
            ax.bar(np.arange(len(f)),f[metric]); ax.set_xticks(np.arange(len(f)),f.method.str.replace('BASELINE_IND_TRF_Q010','IND').str.replace('GP_TRF_Q010','GP').str.replace('TRUE_STATE_ORACLE','Oracle').str.replace('TP_POSTERIOR_MOMENTS','TP'),rotation=20)
            ax.set_title(f'rho={rho}'); ax.set_ylabel(metric)
            if 'coverage' in metric:
                ax.axhline(.95,color='gray',linestyle='--'); ax.set_ylim(0,1.05)
            if metric.startswith(('A_coverage','A_group_coverage','z_error_','A_interval_width')):
                ax.set_title(f'rho={rho}: native posterior diagnostic\nnot calibrated UQ')
        fig.tight_layout(); fig.savefig(folder/(names.get(metric,metric)+'_method_comparison.png'),dpi=130); plt.close(fig)
    for metric in ('A_self_RMSE','A_active_RMSE','B_RMSE','Q_RMSE','state_MSE','observed_log_likelihood'):
        if trajectory.empty or metric not in trajectory:
            continue
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for ax,rho in zip(axes,(0.,.95)):
            for method,f in trajectory[trajectory.rho_u==rho].groupby('method'):
                points=f.groupby('iteration')[metric].mean().dropna()
                ax.plot(points.index,points,label='IND' if method==M0 else 'GP')
            ax.set_title(f'rho={rho}'); ax.set_xlabel('iteration'); ax.set_ylabel(metric); ax.legend()
        fig.tight_layout(); fig.savefig(folder/(('observed_likelihood' if metric=='observed_log_likelihood' else metric)+'_vs_iteration.png'),dpi=130); plt.close(fig)
    detail=json.loads((root/'decision_details.json').read_text())
    for metric in ('A_active','A_self','GC_AUPRC'):
        fig,ax=plt.subplots(figsize=(6,4)); rows=detail['rho_results']
        ax.bar(['rho=0','rho=.95'],[r.get('gap_closed_'+metric,np.nan) for r in rows])
        for value in (0.,.3,.5,1.):
            ax.axhline(value,color='gray',linestyle='--',linewidth=.7)
        ax.set_ylabel('unclipped gap closed '+metric); fig.tight_layout(); fig.savefig(folder/('gap_closed_'+metric+'.png'),dpi=130); plt.close(fig)
