"""37J point metrics: inherited 37G definitions plus declared oracle-gap audits."""
from types import SimpleNamespace
import numpy as np
from src.stats.scale84_metrics import latent_metrics,screen_summary,cluster_bootstrap
from src.stats.gp_ard_diagnostics import coefficient_metrics,spectral_metrics,production_spectra
from src.stats.gp_moment_meg_metrics import point_ranking
from src.stats.tempered_metrics import assess
from src.stats.hybrid_gp_metrics import support_gate


def evaluate(data,fit,oracle,meta,truth_spectra,config,monitor):
    m=len(data['Q'])
    off=~np.eye(m,dtype=bool)
    alpha=np.asarray(fit['alpha_mean']).copy()
    alpha[off&~fit['retained']]=np.inf
    adapter=SimpleNamespace(A_mean_matrices_=fit['A'],n_states=m,alpha_mean_=alpha)
    with monitor.stage('FINAL_LATENT_EVALUATION'):
        latent=latent_metrics(fit['state_mean'],data['x'],meta)
        centered=data['x']-data['x'].mean(axis=0)
        latent['normalized_state_MSE']=float(np.sum((fit['state_mean']-data['x'])**2)/np.sum(centered**2))
        reference=oracle['smoothed']
        delta=reference['global_correlation']-latent['global_correlation']
        gap={**meta,'oracle_global_correlation':reference['global_correlation'],'estimated_global_correlation':latent['global_correlation'],
            'delta_r_oracle':delta,'MSE_ratio_to_oracle':latent['smoothed_state_MSE']/reference['state_MSE'],
            'delta_q10_oracle':reference['q10_source_correlation']-latent['q10_source_correlation'],
            'gap_category':'SMALL' if delta<=.03 else 'MODERATE' if delta<=.08 else 'LARGE'}
    with monitor.stage('A_RECOVERY'):
        recovery,_,edges=coefficient_metrics(adapter,data,meta)
    with monitor.stage('A_NETWORK_RANKING'):
        norm=np.linalg.norm(fit['A'],axis=0)
        norm[~fit['retained']]=0.
        rank_A=point_ranking(data['mask'][off],norm[off],meta,'lag_vector_norm; excluded=0')
    with monitor.stage('SPECTRAL_GC'):
        omega=np.linspace(0,np.pi,config['n_frequencies'])
        spectral,gc_edges,spectra=spectral_metrics(adapter,data,meta,omega,truth_spectra)
        if spectra.shape!=(config['n_frequencies'],m,m) or not np.all(np.isfinite(spectra)):
            raise FloatingPointError('Nonfinite required production spectral-GC pairs/frequencies')
    with monitor.stage('GC_NETWORK_RANKING'):
        integral=np.trapezoid(spectra,omega,axis=0)
        integral[~fit['retained']]=0.
        rank_gc=point_ranking(data['mask'][off],integral[off],meta,'integrated_production_transfer_GC; excluded score=0')
    row={**meta,**latent,**recovery,**spectral,'A_norm_TPR':rank_A['TPR_at_empirical_FPR_le_0p05'],
        'GC_TPR':rank_gc['TPR_at_empirical_FPR_le_0p05'],'A_norm_AUPRC':rank_A['AUPRC'],'GC_AUPRC':rank_gc['AUPRC'],
        'converged':fit['converged'],'unstable_raw_final_fit':fit['last_iteration']['spectral_radius_before_projection']>=1.,
        'n_iter':fit['n_iter'],'final_radius':fit['final_radius']}
    return {'row':row,'latent':latent,'A_recovery':recovery,'ranking_A':rank_A,'gc_ranking':rank_gc,
        'spectral':spectral,'oracle_gap':gap,'edges':edges,'gc_edges':gc_edges,'A_norm_scores':norm,'integrated_GC_scores':integral}


def audit_support(support,truth,meta):
    summary=screen_summary(support,truth,meta)
    rows=[]
    m=len(truth)
    retained=support['retained']&~np.eye(m,dtype=bool)
    for target in range(m):
        active=int(np.sum(truth[target]))
        selected=int(retained[target].sum())
        hits=int(np.sum(retained[target]&truth[target]))
        rows.append({**meta,'target':target,'true_active_in_degree':active,'selected_support_size':selected,
            'true_active_retained':hits,'target_recall':hits/active if active else 1.,
            'target_precision':hits/selected if selected else 0.})
    degrees=np.sum(truth,axis=1)
    capacity={**meta,'maximum_true_in_degree':int(degrees.max()),'number_targets_true_in_degree_gt_16':int(np.sum(degrees>16)),
        'fraction_targets_true_in_degree_gt_16':float(np.mean(degrees>16)),
        'unavoidable_missed_edges_at_cap_16':int(np.maximum(degrees-16,0).sum()),
        'observed_missed_active_edges':int(np.sum(truth&~retained)),
        'interpretation':'capacity misses are a lower bound from true degree>16; remaining misses reflect ranking/duplicate-overlap budgets'}
    classes=support['provenance']
    summary.update(alpha_only_count=int(np.sum(classes==2)),moment_only_count=int(np.sum(classes==3)),consensus_count=int(np.sum(classes==1)),
        fraction_targets_recall_1=float(np.mean([r['target_recall']==1. for r in rows])),
        fraction_targets_recall_ge_0p8=float(np.mean([r['target_recall']>=.8 for r in rows])),
        fraction_targets_with_any_missed_active_edge=float(np.mean([r['true_active_retained']<r['true_active_in_degree'] for r in rows])))
    return summary,rows,capacity


def describe(evaluations,support_rows,benchmark):
    result=assess(evaluations,'G2_TDC_025',expected=9,identity='IND-HARD-REFIT')
    original=support_gate(support_rows,.95,.90)
    usable=support_gate(support_rows,.90,.85)
    h=result['method_means']['G2_TDC_025']
    retention={'active_RMSE':h['active_RMSE']<=1.25*benchmark['active_RMSE'],
        'zero_RMSE':h['zero_RMSE']<=1.25*benchmark['zero_RMSE'],
        'spectral_GC_NRMSE':h['active_spectral_gc_NRMSE']<=1.25*benchmark['active_spectral_gc_NRMSE'],
        'A_norm_AUPRC':h['A_norm_AUPRC']>=.85*benchmark['A_norm_AUPRC'],
        'GC_AUPRC':h['GC_AUPRC']>=.85*benchmark['GC_AUPRC'],
        'latent_correlation':h['global_correlation']>=benchmark['global_correlation']-.05}
    result.update(ORIGINAL_SCREEN_GATE=original,SCALE_SCREEN_USABLE=usable,strong_absolute_retention=retention,
        descriptive_only=True,used_for_pilot_continuation=False)
    if not original['passed']:
        status='SCALE_84X155_SCREEN_DEGRADED'
    elif not result['checks']['incremental_value']:
        status='SCALE_84X155_GP_INCREMENTAL_VALUE_LOST'
    elif not all(retention.values()):
        status='SCALE_84X155_ESTIMATOR_ACCURACY_DEGRADED'
    elif not result['passed']:
        status='SCALE_84X155_COMPLETED_WITH_MIXED_DEGRADATION'
    else:
        status='SCALE_84X155_PRODUCTION_VALIDATED'
    return status,result
