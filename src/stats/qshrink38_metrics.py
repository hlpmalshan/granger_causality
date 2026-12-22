"""Reuse 38A definitions and add explicit shrinkage feasibility diagnostics."""
import numpy as np
from src.stats.bq38_metrics import evaluate as historical_evaluate
from src.stats.edge_uq_reporting import correlation

ERRORS=('active_RMSE','B_RMSE','smoothed_state_MSE','active_spectral_gc_NRMSE')


def evaluate(data,fit,meta,truth,config,monitor):
    result=historical_evaluate(data,fit,meta,truth,config,monitor)
    row=result['row']; off=~np.eye(len(data['Q']),dtype=bool)
    row.update(A_relative_Frobenius_error=float(np.linalg.norm(fit['A']-data['A'])/np.linalg.norm(data['A'])),
        B_relative_Frobenius_error=row['B_relative_error'],global_latent_correlation=row['global_correlation'],
        state_MSE=row['smoothed_state_MSE'],state_NMSE=row['normalized_state_MSE'],
        Q_diag_correlation=correlation(np.diag(fit['Q']),np.diag(data['Q'])))
    result['A_recovery'].update(A_relative_Frobenius_error=row['A_relative_Frobenius_error'],
        A_active_RMSE=row['active_RMSE'],A_zero_RMSE=row['zero_RMSE'],active_lag_vector_RMSE=row['active_edge_lag_vector_RMSE'])
    result['B_recovery']['B_relative_Frobenius_error']=row['B_relative_Frobenius_error']
    result['latent'].update(global_latent_correlation=row['global_latent_correlation'],state_MSE=row['state_MSE'],state_NMSE=row['state_NMSE'])
    result['spectral'].update(active_spectral_GC_NRMSE=row['active_spectral_gc_NRMSE'],
        mean_GC_curve_correlation=row['mean_curve_correlation'],peak_frequency_error=row['mean_peak_frequency_error'])
    for prefix,ranking in (('A',result['A_ranking']),('GC',result['GC_ranking'])):
        row.update({prefix+'_'+key:ranking[key] for key in ('ROC_AUC','AUPRC','TPR_at_empirical_FPR_le_0p05','precision_at_empirical_FPR_le_0p05')})
    q,error=np.diag(fit['Q']),np.diag(fit['Q'])-np.diag(data['Q'])
    result['Q_recovery'].update(Q_diag_correlation=row['Q_diag_correlation'],Q_mean_bias=float(error.mean()),
        Q_min_bias=float(q.min()-np.diag(data['Q']).min()),Q_max_bias=float(q.max()-np.diag(data['Q']).max()))
    trace=fit.get('q_trace',[])
    ratios=[r['q_min_over_median'] for r in trace]
    streak=longest=0
    for value in ratios:
        streak=streak+1 if value<.05 else 0; longest=max(longest,streak)
    changes=[r['signed_loglik_change'] for r in trace]
    initial=fit.get('initial_observed_likelihood',fit['last_iteration']['observed_log_likelihood'])
    final=fit['last_iteration']['observed_log_likelihood']
    gross=bool(final<initial-.01*max(abs(initial),1.))
    diagnostics=dict(converged=fit['converged'],n_iter=fit['n_iter'],q_min=float(q.min()),q_max=float(q.max()),
        q_median=float(np.median(q)),CV_Q=float(q.std(ddof=0)/q.mean()),q_min_over_median=float(q.min()/np.median(q)),
        collapse_longest_streak=longest,Q_VARIANCE_COLLAPSE_WARNING=longest>=25,
        number_loglik_decreases=sum(x<0 for x in changes),largest_loglik_decrease=max([-x for x in changes if x<0],default=0.),
        initial_observed_likelihood=initial,final_observed_likelihood=final,gross_likelihood_deterioration=gross,
        median_lambda=float(np.median([r['lambda_value'] for r in trace])) if trace else 0.,
        repeated_Q_floor=fit['Q_floor_repeated_suspicious'],stable=bool(fit['final_radius']<1.),
        finite_positive_Q=bool(np.all(np.isfinite(q)) and np.all(q>0)),numerically_valid=fit.get('failure_category') not in ('NUMERICAL_LINEAR_ALGEBRA_FAILURE','WORKER_FAILURE'))
    diagnostics['feasible']=bool(diagnostics['converged'] and diagnostics['finite_positive_Q'] and not diagnostics['repeated_Q_floor']
        and diagnostics['stable'] and diagnostics['numerically_valid'] and not gross)
    diagnostics['Q_VARIANCE_COLLAPSE_PATHOLOGY']=bool(diagnostics['repeated_Q_floor'] or
        diagnostics['Q_VARIANCE_COLLAPSE_WARNING'] and diagnostics['q_min_over_median']<.05 and
        fit['last_iteration'].get('Q_relative_change',float('inf'))>=1e-4)
    row.update(diagnostics,failure_category=fit.get('failure_category'))
    result['diagnostics']=diagnostics
    return result
